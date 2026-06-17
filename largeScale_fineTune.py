import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from configs import Config
from dataset import collate_fn
from lance_dataset import LanceEEGPretrainDataset
from prefetch_loader import PrefetchLoader
from model import EEGPretrainModel
from utils import set_seed, ensure_dir_for_file

from dataclasses import asdict

import csv

from lance_dataset import (
    MultiLanceEEGPretrainDataset,
    load_storage_options,
    load_lance_part_paths,
)


class BatchedSubset(Dataset):
    """
    保留底层 dataset.__getitems__ 批量读取能力的子集包装器。
    """

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = [int(i) for i in indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[int(idx)]]

    def __getitems__(self, idxs):
        mapped_indices = [self.indices[int(i)] for i in idxs]
        if hasattr(self.dataset, "__getitems__"):
            return self.dataset.__getitems__(mapped_indices)
        return [self.dataset[i] for i in mapped_indices]


class EEGDownstreamClassifier(nn.Module):
    """
    EEG 下游分类模型。

    支持:
        1. linear_probe: 冻结 backbone，只训练分类头
        2. finetune: backbone 和分类头一起训练

    流程:
        token_inputs
        -> pretrained backbone token embeddings
        -> valid token mean pooling
        -> classification head
        -> logits [B, num_classes]
    """

    def __init__(
        self,
        backbone,
        d_model,
        num_classes,
        probe_layer_idx=None,
        freeze_backbone=False,
        use_mlp_head=False,
        mlp_hidden_dim=512,
        head_dropout=0.0,
        num_tokens=None,
    ):
        super().__init__()

        self.backbone = backbone
        self.probe_layer_idx = probe_layer_idx
        self.freeze_backbone = freeze_backbone

        for param in self.backbone.parameters():
            param.requires_grad = not freeze_backbone

        if num_tokens is None:
            head_input_dim = d_model
        else:
            head_input_dim = num_tokens * d_model

        if use_mlp_head:
            self.head = nn.Sequential(
                nn.Linear(head_input_dim, mlp_hidden_dim),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(mlp_hidden_dim, num_classes),
            )
        else:
            self.head = nn.Linear(head_input_dim, num_classes)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def flatten_valid_tokens(self, token_embeddings, token_valid_mask):
        """
        Args:
            token_embeddings: [B, S, d_model]
            token_valid_mask: [B, S]

        Returns:
            flattened: [B, S * d_model]
        """
        valid_mask = token_valid_mask.unsqueeze(-1).float()
        token_embeddings = token_embeddings * valid_mask
        flattened = token_embeddings.flatten(start_dim=1)
        return flattened

    def pool_valid_tokens(self, token_embeddings, token_valid_mask):
        """
        Args:
            token_embeddings: [B, S, d_model]
            token_valid_mask: [B, S]

        Returns:
            pooled: [B, d_model]
        """
        valid_mask = token_valid_mask.unsqueeze(-1).float()
        pooled = (token_embeddings * valid_mask).sum(dim=1)
        denom = valid_mask.sum(dim=1).clamp_min(1.0)
        pooled = pooled / denom
        return pooled

    def forward(
        self,
        token_inputs,
        token_channel_indices,
        token_time_indices,
        token_valid_mask,
    ):
        if self.freeze_backbone:
            with torch.no_grad():
                token_embeddings = self.backbone.extract_token_embeddings(
                    token_inputs=token_inputs,
                    token_channel_indices=token_channel_indices,
                    token_time_indices=token_time_indices,
                    return_layer_idx=self.probe_layer_idx,
                )
        else:
            token_embeddings = self.backbone.extract_token_embeddings(
                token_inputs=token_inputs,
                token_channel_indices=token_channel_indices,
                token_time_indices=token_time_indices,
                return_layer_idx=self.probe_layer_idx,
            )

        flattened = self.flatten_valid_tokens(
            token_embeddings=token_embeddings,
            token_valid_mask=token_valid_mask,
        )

        logits = self.head(flattened)
        return logits


def compute_shape_params(cfg):
    patch_len = int(round(cfg.data.patch_seconds * cfg.data.target_sfreq))
    patch_stride = int(round(cfg.data.patch_stride_seconds * cfg.data.target_sfreq))
    total_points = int(round(cfg.data.clip_seconds * cfg.data.target_sfreq))

    num_time_patches = int(
        np.floor((total_points - patch_len) / patch_stride) + 1
    )

    if num_time_patches <= 0:
        raise ValueError(
            f"num_time_patches <= 0. "
            f"Please check clip_seconds={cfg.data.clip_seconds}, "
            f"patch_seconds={cfg.data.patch_seconds}, "
            f"target_sfreq={cfg.data.target_sfreq}"
        )

    num_tokens = cfg.data.n_channels * num_time_patches
    frames_per_patch = int(round(cfg.data.patch_seconds / cfg.data.target_frame_seconds))
    n_bands = len(cfg.data.band_defs)

    return {
        "patch_len": patch_len,
        "patch_stride": patch_stride,
        "total_points": total_points,
        "num_time_patches": num_time_patches,
        "num_tokens": num_tokens,
        "frames_per_patch": frames_per_patch,
        "n_bands": n_bands,
    }


def move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            if value.device.type == "cpu":
                moved[key] = value.to(device, non_blocking=True)
            else:
                moved[key] = value
        else:
            moved[key] = value
    return moved


def get_labels_from_batch(batch):
    for key in ["label", "labels", "y"]:
        if key in batch:
            labels = batch[key].long()
            return labels.view(-1)

    raise KeyError(
        "Cannot find label field in batch. "
        "Expected one of: label, labels, y. "
        f"Available keys: {list(batch.keys())}"
    )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_probe_layer_idx(depth, probe_layer_ratio):
    probe_layer_idx = int(round(depth * probe_layer_ratio)) - 1
    probe_layer_idx = max(0, min(probe_layer_idx, depth - 1))
    return probe_layer_idx


def get_cfg_value(obj, name, default):
    return getattr(obj, name, default)


def load_downstream_dataset(cfg):
    print("\n===== Loading Downstream EEG Samples From Lance =====")

    if cfg.data.use_multi_lance_parts:
        storage_options = load_storage_options(cfg.data.storage_options_path)
        part_paths = load_lance_part_paths(cfg.data.lance_part_list_file)

        dataset = MultiLanceEEGPretrainDataset(
            lance_paths=part_paths,
            storage_options=storage_options,
        )

        print("use_multi_lance_parts: True")
        print("lance_part_list_file:", cfg.data.lance_part_list_file)
    else:
        storage_options = None
        if getattr(cfg.data, "storage_options_path", None):
            storage_options = load_storage_options(cfg.data.storage_options_path)

        dataset = LanceEEGPretrainDataset(
            lance_path=cfg.data.lance_path,
            storage_options=storage_options,
        )

        print("use_multi_lance_parts: False")
        print("lance_path:", cfg.data.lance_path)

    print("dataset size:", len(dataset))

    if len(dataset) < 2:
        raise ValueError("Too few samples. Need at least 2 for train/val split.")

    s0 = dataset[0]

    print("\nFirst downstream Lance sample:")
    print("  token_inputs:          ", tuple(s0["token_inputs"].shape))
    print("  token_channel_indices: ", tuple(s0["token_channel_indices"].shape))
    print("  token_time_indices:    ", tuple(s0["token_time_indices"].shape))
    print("  token_valid_mask:      ", tuple(s0["token_valid_mask"].shape))

    if "channel_valid_mask" in s0:
        print("  channel_valid_mask:    ", tuple(s0["channel_valid_mask"].shape))
        print("  valid channels:        ", int(s0["channel_valid_mask"].sum().item()), "/ 64")

    label_key = None
    for key in ["label", "labels", "y"]:
        if key in s0:
            label_key = key
            break

    if label_key is None:
        raise KeyError(
            "First sample has no label field. "
            "Expected one of: label, labels, y. "
            f"Available keys: {list(s0.keys())}"
        )

    label_value = s0[label_key]
    if torch.is_tensor(label_value):
        label_value_print = label_value.item() if label_value.numel() == 1 else label_value
    else:
        label_value_print = label_value

    print(f"  label key:             {label_key}")
    print(f"  label value:           {label_value_print}")

    return dataset


def build_train_val_split(dataset, cfg):
    """
    顺序划分 train/val。

    假设 dataset 已经按照 subject 排序：
        前 train_fraction 的样本作为训练集
        后 1 - train_fraction 的样本作为验证集

    这种情况下，如果原始数据确实按被试连续排列，
    那么该划分近似于跨被试划分。
    """
    n_total = len(dataset)

    train_fraction = float(cfg.finetune.train_fraction)
    if train_fraction <= 0.0 or train_fraction >= 1.0:
        raise ValueError(
            f"Invalid cfg.finetune.train_fraction={train_fraction}. "
            "Expected in (0, 1)."
        )

    n_train = max(1, int(n_total * train_fraction))
    n_val = n_total - n_train

    if n_val == 0:
        n_train = n_total - 1
        n_val = 1

    all_indices = list(range(n_total))

    train_indices = all_indices[:n_train]
    val_indices = all_indices[n_train:]

    train_set = BatchedSubset(dataset, train_indices)
    val_set = BatchedSubset(dataset, val_indices)

    print("\n===== Downstream Sequential Train/Val Split =====")
    print("Split mode: sequential, no shuffle")
    print(f"total samples: {n_total}")
    print(f"train samples: {len(train_set)}")
    print(f"val samples:   {len(val_set)}")
    print(f"train index range: {train_indices[0]} ~ {train_indices[-1]}")
    print(f"val index range:   {val_indices[0]} ~ {val_indices[-1]}")

    return train_set, val_set


def build_loaders(train_set, val_set, cfg, device):
    train_batch_size = min(cfg.finetune.batch_size, len(train_set))
    val_batch_size = min(cfg.finetune.batch_size, len(val_set))

    pin_memory = str(device).startswith("cuda")

    base_train_loader = DataLoader(
        train_set,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=cfg.finetune.num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        drop_last=False,
    )

    base_val_loader = DataLoader(
        val_set,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=cfg.finetune.num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        drop_last=False,
    )

    use_prefetch_loader = get_cfg_value(cfg.finetune, "use_prefetch_loader", True)
    prefetch = get_cfg_value(cfg.finetune, "prefetch", 2)

    if use_prefetch_loader:
        train_loader = PrefetchLoader(
            base_train_loader,
            device=device,
            prefetch=prefetch,
        )
        val_loader = PrefetchLoader(
            base_val_loader,
            device=device,
            prefetch=prefetch,
        )
        print(f"PrefetchLoader enabled: prefetch={prefetch}")
    else:
        train_loader = base_train_loader
        val_loader = base_val_loader
        print("PrefetchLoader disabled")

    return train_loader, val_loader


def strip_module_prefix(state_dict):
    if not any(key.startswith("module.") for key in state_dict.keys()):
        return state_dict

    return {
        key.replace("module.", "", 1): value
        for key, value in state_dict.items()
    }


def build_backbone(cfg, shape_params, device):
    backbone = EEGPretrainModel(
        input_dim=shape_params["patch_len"],
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        depth=cfg.model.depth,
        mlp_ratio=cfg.model.mlp_ratio,
        dropout=cfg.model.dropout,
        n_channels=cfg.data.n_channels,
        n_time_patches=shape_params["num_time_patches"],
        n_bands=shape_params["n_bands"],
        frames_per_patch=shape_params["frames_per_patch"],
    ).to(device)

    ckpt_path = cfg.finetune.pretrained_ckpt_path

    print("\n===== Loading Pretrained Checkpoint =====")
    print("pretrained_ckpt_path:", ckpt_path)

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    state_dict = strip_module_prefix(state_dict)

    missing_keys, unexpected_keys = backbone.load_state_dict(state_dict, strict=False)

    if len(missing_keys) > 0:
        print("Missing keys when loading backbone:")
        for key in missing_keys:
            print("  ", key)

    if len(unexpected_keys) > 0:
        print("Unexpected keys when loading backbone:")
        for key in unexpected_keys:
            print("  ", key)

    print("Pretrained backbone loaded.")

    return backbone


def build_downstream_model(cfg, backbone, device, shape_params):
    mode = get_cfg_value(cfg.finetune, "mode", "finetune")

    if mode not in ["linear_probe", "finetune"]:
        raise ValueError(
            f"Invalid cfg.finetune.mode={mode}. "
            "Expected 'linear_probe' or 'finetune'."
        )

    freeze_backbone = mode == "linear_probe"

    probe_layer_ratio = get_cfg_value(cfg.finetune, "probe_layer_ratio", 1.0)
    probe_layer_idx = compute_probe_layer_idx(
        depth=cfg.model.depth,
        probe_layer_ratio=probe_layer_ratio,
    )

    model = EEGDownstreamClassifier(
        backbone=backbone,
        d_model=cfg.model.d_model,
        num_classes=cfg.finetune.num_classes,
        probe_layer_idx=probe_layer_idx,
        freeze_backbone=freeze_backbone,
        use_mlp_head=get_cfg_value(cfg.finetune, "use_mlp_head", False),
        mlp_hidden_dim=get_cfg_value(cfg.finetune, "mlp_hidden_dim", 512),
        head_dropout=get_cfg_value(cfg.finetune, "head_dropout", 0.0),
        num_tokens=shape_params["num_tokens"],
    ).to(device)

    print("\n===== Building Downstream Classifier =====")
    print(f"mode:               {mode}")
    print(f"freeze_backbone:    {freeze_backbone}")
    print(f"probe_layer_ratio:  {probe_layer_ratio}")
    print(f"probe_layer_idx:    {probe_layer_idx} / {cfg.model.depth - 1}")
    print(f"num_classes:        {cfg.finetune.num_classes}")
    print(f"use_mlp_head:       {get_cfg_value(cfg.finetune, 'use_mlp_head', False)}")
    print(f"trainable params:   {count_parameters(model):,}")

    return model, probe_layer_idx


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        labels = get_labels_from_batch(batch)

        logits = model(
            token_inputs=batch["token_inputs"],
            token_channel_indices=batch["token_channel_indices"],
            token_time_indices=batch["token_time_indices"],
            token_valid_mask=batch["token_valid_mask"],
        )

        loss = criterion(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=-1) == labels).sum().item()
        total_count += batch_size

    avg_loss = total_loss / max(total_count, 1)
    avg_acc = total_correct / max(total_count, 1)

    return avg_loss, avg_acc


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        labels = get_labels_from_batch(batch)

        logits = model(
            token_inputs=batch["token_inputs"],
            token_channel_indices=batch["token_channel_indices"],
            token_time_indices=batch["token_time_indices"],
            token_valid_mask=batch["token_valid_mask"],
        )

        loss = criterion(logits, labels)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=-1) == labels).sum().item()
        total_count += batch_size

    avg_loss = total_loss / max(total_count, 1)
    avg_acc = total_correct / max(total_count, 1)

    return avg_loss, avg_acc


def save_downstream_checkpoint(
    save_path,
    model,
    cfg,
    shape_params,
    probe_layer_idx,
    epoch,
    train_loss,
    train_acc,
    val_loss,
    val_acc,
    is_best,
):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "head_state_dict": model.head.state_dict(),
            "backbone_state_dict": model.backbone.state_dict(),
            "pretrained_ckpt_path": cfg.finetune.pretrained_ckpt_path,
            "probe_layer_idx": probe_layer_idx,
            "probe_layer_ratio": get_cfg_value(cfg.finetune, "probe_layer_ratio", 1.0),
            "mode": get_cfg_value(cfg.finetune, "mode", "finetune"),
            "config": cfg,
            "shape_params": shape_params,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "is_best": is_best,
        },
        save_path,
    )


def run_one_checkpoint(
    cfg,
    shape_params,
    train_loader,
    val_loader,
    device,
    ckpt_name,
    ckpt_path,
    data_fraction,
):
    cfg.finetune.pretrained_ckpt_path = ckpt_path

    save_dir = os.path.dirname(cfg.finetune.save_path)
    os.makedirs(save_dir, exist_ok=True)

    base_save_name = os.path.basename(cfg.finetune.save_path).replace(".pt", "")
    run_save_path = os.path.join(
        save_dir,
        f"{base_save_name}_{ckpt_name}.pt",
    )

    print("\n" + "=" * 80)
    print(f"Running downstream training for checkpoint: {ckpt_name}")
    print(f"data_fraction: {data_fraction}")
    print(f"ckpt_path:     {ckpt_path}")
    print(f"save_path:     {run_save_path}")
    print("=" * 80)

    backbone = build_backbone(cfg, shape_params, device)

    model, probe_layer_idx = build_downstream_model(
        cfg=cfg,
        backbone=backbone,
        device=device,
        shape_params=shape_params,
    )

    backbone_lr = get_cfg_value(cfg.finetune, "backbone_lr", cfg.finetune.lr)
    head_lr = get_cfg_value(cfg.finetune, "head_lr", cfg.finetune.lr)

    if get_cfg_value(cfg.finetune, "mode", "finetune") == "finetune":
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": model.backbone.parameters(),
                    "lr": backbone_lr,
                },
                {
                    "params": model.head.parameters(),
                    "lr": head_lr,
                },
            ],
            weight_decay=cfg.finetune.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=head_lr,
            weight_decay=cfg.finetune.weight_decay,
        )

    criterion = nn.CrossEntropyLoss()

    best_val_acc = -float("inf")
    best_val_loss = float("inf")
    best_epoch = -1

    for epoch in range(cfg.finetune.num_epochs):
        print(f"\n===== {ckpt_name} | Epoch {epoch + 1}/{cfg.finetune.num_epochs} =====")

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )

        val_loss, val_acc = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"{ckpt_name} | Epoch {epoch + 1}: "
            f"train_loss={train_loss:.6f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_loss:.6f}, val_acc={val_acc:.4f}"
        )

        if cfg.finetune.metric_for_best == "val_loss":
            is_best = val_loss < best_val_loss
        elif cfg.finetune.metric_for_best == "val_acc":
            is_best = val_acc > best_val_acc
        else:
            raise ValueError(
                f"Invalid metric_for_best={cfg.finetune.metric_for_best}. "
                "Expected 'val_acc' or 'val_loss'."
            )

        if is_best:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch + 1

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "head_state_dict": model.head.state_dict(),
                    "backbone_state_dict": model.backbone.state_dict(),
                    "config": asdict(cfg),
                    "shape_params": shape_params,
                    "pretrained_ckpt_name": ckpt_name,
                    "pretrained_ckpt_path": ckpt_path,
                    "data_fraction": data_fraction,
                    "probe_layer_idx": probe_layer_idx,
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "is_best": True,
                },
                run_save_path,
            )

            print(f"New best saved to: {run_save_path}")

    result = {
        "ckpt_name": ckpt_name,
        "ckpt_path": ckpt_path,
        "data_fraction": data_fraction,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "save_path": run_save_path,
    }

    print("\n===== Result =====")
    print(result)

    return result


def main():
    cfg = Config()

    set_seed(cfg.finetune.seed)

    device = cfg.finetune.device
    print("Using device:", device)

    shape_params = compute_shape_params(cfg)

    print("\n===== Shape Params =====")
    for key, value in shape_params.items():
        print(f"{key}: {value}")

    dataset = load_downstream_dataset(cfg)

    train_set, val_set = build_train_val_split(dataset, cfg)

    train_loader, val_loader = build_loaders(
        train_set=train_set,
        val_set=val_set,
        cfg=cfg,
        device=device,
    )

    results = []

    for ckpt_info in cfg.finetune.pretrained_ckpt_list:
        ckpt_name = ckpt_info["name"]
        ckpt_path = ckpt_info["path"]
        data_fraction = ckpt_info["data_fraction"]

        set_seed(cfg.finetune.seed)

        result = run_one_checkpoint(
            cfg=cfg,
            shape_params=shape_params,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            ckpt_name=ckpt_name,
            ckpt_path=ckpt_path,
            data_fraction=data_fraction,
        )

        results.append(result)

    result_csv = cfg.finetune.scaling_result_csv
    os.makedirs(os.path.dirname(result_csv), exist_ok=True)

    with open(result_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "ckpt_name",
                "ckpt_path",
                "data_fraction",
                "best_epoch",
                "best_val_acc",
                "best_val_loss",
                "save_path",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n===== Scaling Results =====")
    for result in results:
        print(
            f"{result['ckpt_name']}: "
            f"fraction={result['data_fraction']}, "
            f"best_val_acc={result['best_val_acc']:.4f}, "
            f"best_val_loss={result['best_val_loss']:.6f}, "
            f"best_epoch={result['best_epoch']}"
        )

    print(f"\nSaved scaling results to: {result_csv}")
    print("\nDone.")


if __name__ == "__main__":
    main()
