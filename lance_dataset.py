import bisect
import json

import lance
import numpy as np
import torch
from torch.utils.data import Dataset


def load_storage_options(storage_options_path):
    with open(storage_options_path, "r", encoding="utf-8") as f:
        storage_options = json.load(f)
    return {k: str(v) for k, v in storage_options.items()}


def load_lance_part_paths(list_file):
    part_paths = []
    with open(list_file, "r", encoding="utf-8") as f:
        for line in f:
            path = line.strip()
            if not path:
                continue
            part_paths.append(path)
    return part_paths


class LanceEEGPretrainDataset(Dataset):
    COLUMNS = [
        "num_tokens",
        "patch_len",
        "n_bands",
        "frames_per_patch",
        "n_channels",
        "token_inputs",
        "targets",
        "token_channel_indices",
        "token_time_indices",
        "token_valid_mask",
        "channel_valid_mask",
        "label",
    ]


    def __init__(self, lance_path, storage_options=None):
        self.lance_path = lance_path
        self.storage_options = storage_options
        self.ds = None
        self.length = self._get_length()

    def _open(self):
        if self.ds is None:
            if self.storage_options is None:
                self.ds = lance.dataset(self.lance_path)
            else:
                self.ds = lance.dataset(
                    self.lance_path,
                    storage_options=self.storage_options,
                )
        return self.ds

    def _get_length(self):
        ds = self._open()
        return ds.count_rows()

    def __len__(self):
        return self.length

    def _row_to_sample(self, row):
        num_tokens = int(row["num_tokens"])
        patch_len = int(row["patch_len"])
        n_bands = int(row["n_bands"])
        frames_per_patch = int(row["frames_per_patch"])
        n_channels = int(row["n_channels"])
        label = int(row["label"])

        token_inputs = np.asarray(row["token_inputs"], dtype=np.float32).reshape(
            num_tokens, patch_len
        )
        targets = np.asarray(row["targets"], dtype=np.float32).reshape(
            num_tokens, n_bands, frames_per_patch
        )
        token_channel_indices = np.asarray(row["token_channel_indices"], dtype=np.int64)
        token_time_indices = np.asarray(row["token_time_indices"], dtype=np.int64)
        token_valid_mask = np.asarray(row["token_valid_mask"], dtype=np.float32)
        channel_valid_mask = np.asarray(row["channel_valid_mask"], dtype=np.float32)

        if channel_valid_mask.shape[0] != n_channels:
            raise ValueError(
                f"channel_valid_mask shape mismatch: {channel_valid_mask.shape[0]} != {n_channels}"
            )

        return {
            "token_inputs": torch.from_numpy(token_inputs),
            "targets": torch.from_numpy(targets),
            "token_channel_indices": torch.from_numpy(token_channel_indices),
            "token_time_indices": torch.from_numpy(token_time_indices),
            "token_valid_mask": torch.from_numpy(token_valid_mask),
            "channel_valid_mask": torch.from_numpy(channel_valid_mask),
            "label": torch.tensor(label, dtype=torch.long),
        }

    def __getitem__(self, idx):
        ds = self._open()
        batch = ds.take(indices=[int(idx)], columns=self.COLUMNS)
        row = batch.to_pylist()[0]
        return self._row_to_sample(row)

    def __getitems__(self, indices):
        ds = self._open()
        if len(indices) == 0:
            return []

        indices = [int(i) for i in indices]
        batch = ds.take(indices=indices, columns=self.COLUMNS)
        rows = batch.to_pylist()
        return [self._row_to_sample(row) for row in rows]


class MultiLanceEEGPretrainDataset(Dataset):
    """
    把多个 .lance 分片包装成一个总数据集。
    """

    def __init__(self, lance_paths, storage_options=None):
        if len(lance_paths) == 0:
            raise ValueError("lance_paths is empty")

        self.datasets = [
            LanceEEGPretrainDataset(
                lance_path=path,
                storage_options=storage_options,
            )
            for path in lance_paths
        ]

        self.lengths = [len(ds) for ds in self.datasets]
        self.cumulative_sizes = []
        total = 0
        for n in self.lengths:
            total += n
            self.cumulative_sizes.append(total)

    def __len__(self):
        return self.cumulative_sizes[-1]

    def _locate_index(self, idx):
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"index {idx} out of range")

        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        prev_cum = 0 if dataset_idx == 0 else self.cumulative_sizes[dataset_idx - 1]
        sample_idx = idx - prev_cum
        return dataset_idx, sample_idx

    def __getitem__(self, idx):
        dataset_idx, sample_idx = self._locate_index(int(idx))
        return self.datasets[dataset_idx][sample_idx]

    def __getitems__(self, indices):
        if len(indices) == 0:
            return []

        grouped = {}
        ordered_positions = []

        for pos, idx in enumerate(indices):
            dataset_idx, sample_idx = self._locate_index(int(idx))
            if dataset_idx not in grouped:
                grouped[dataset_idx] = []
            grouped[dataset_idx].append((pos, sample_idx))
            ordered_positions.append((pos, dataset_idx))

        outputs = [None] * len(indices)

        for dataset_idx, items in grouped.items():
            local_indices = [sample_idx for _, sample_idx in items]
            samples = self.datasets[dataset_idx].__getitems__(local_indices)
            for (pos, _), sample in zip(items, samples):
                outputs[pos] = sample

        return outputs
