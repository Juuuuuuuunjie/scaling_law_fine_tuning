import torch
import lance
from configs import Config
from lance_dataset import (
    LanceEEGPretrainDataset,
    MultiLanceEEGPretrainDataset,
    load_storage_options,
    load_lance_part_paths,
)

cfg = Config()

storage_options = None
if getattr(cfg.data, "storage_options_path", None):
    storage_options = load_storage_options(cfg.data.storage_options_path)

if cfg.data.use_multi_lance_parts:
    part_paths = load_lance_part_paths(cfg.data.lance_part_list_file)
    dataset = MultiLanceEEGPretrainDataset(
        lance_paths=part_paths,
        storage_options=storage_options,
    )
    raw_path = part_paths[0]
else:
    dataset = LanceEEGPretrainDataset(
        lance_path=cfg.data.lance_path,
    )
    raw_path = cfg.data.lance_path

print("dataset len:", len(dataset))

sample = dataset[0]
print("sample type:", type(sample))
print("sample keys:", list(sample.keys()))

for k, v in sample.items():
    print("\nKEY:", k)
    print("  type:", type(v))
    if torch.is_tensor(v):
        print("  shape:", tuple(v.shape))
        print("  dtype:", v.dtype)
        print("  device:", v.device)
        if v.numel() <= 20:
            print("  value:", v)
        else:
            print("  min:", v.min().item() if v.is_floating_point() else v.min().item())
            print("  max:", v.max().item() if v.is_floating_point() else v.max().item())
    else:
        print("  value:", v)

