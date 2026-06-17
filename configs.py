from dataclasses import dataclass, field


@dataclass
class DataConfig:

    use_multi_lance_parts: bool = True

    set_paths: list = field(default_factory=lambda: [
        "data/sub01_01_EC.set",
    ])

    lance_path: str = "data/pretrain_processed.lance"

    lance_part_list_file: str = "./part_paths.txt"
    storage_options_path: str = "./storage_options.json"

    convert_v_to_uv: bool = True
    clip_seconds: float = 10.0
    clip_stride_seconds: float = 10.0
    target_sfreq: float = 100.0
    n_channels: int = 64
    patch_seconds: float = 1.0
    patch_stride_seconds: float = 1.0
    target_frame_seconds: float = 0.2
    stft_window_seconds: float = 1.0
    stft_hop_seconds: float = 0.1
    band_defs: list = field(default_factory=lambda: [
        ("delta", 1.0, 4.0),
        ("theta", 4.0, 8.0),
        ("alpha", 8.0, 13.0),
        ("beta", 13.0, 30.0),
        ("gamma_low", 30.0, 45.0),
    ])
    eps: float = 1e-6


@dataclass
class MaskConfig:
    """
    mask 相关配置。
    """
    mask_ratio: float = 0.5
    min_block_tokens: int = 4
    max_block_tokens: int = 32


@dataclass
class ModelConfig:
    """
    模型相关配置。
    """
    d_model: int = 512
    n_heads: int = 8
    depth: int = 12
    mlp_ratio: float = 4.0
    dropout: float = 0.1


@dataclass
class TrainConfig:
    """
    预训练相关配置。
    """

    scaling_fractions: list = field(default_factory=lambda: [
        0.1,
        0.2,
        0.3,
        0.5,
        1.0,
    ])

    seed: int = 42
    device: str = "cuda"

    batch_size: int = 64
    num_workers: int = 0

    use_prefetch_loader: bool = True
    prefetch: int = 2

    num_epochs: int = 1

    lr: float = 1e-4
    weight_decay: float = 1e-5

    print_every: int = 5

    # save_path: str = "/mnt/tos/LargeScaleScalingLawResults/checkpoints/pretrain_checkpoint.pt"
    vis_dir: str = "/mnt/tos/LargeScaleScalingLawResults/results/outputs/reconstruction_train"



@dataclass
class FinetuneConfig:
    """
    下游分类微调配置。

    mode:
        "linear_probe": 冻结预训练 backbone，只训练分类头
        "finetune":     backbone + 分类头一起训练
    """

    seed: int = 42
    device: str = "cuda"

    batch_size: int = 64
    num_workers: int = 0

    use_prefetch_loader: bool = True
    prefetch: int = 2

    num_epochs: int = 20


    lr: float = 1e-4
    backbone_lr: float = 1e-5
    head_lr: float = 1e-4
    weight_decay: float = 1e-4

    probe_layer_ratio: float = 0.75

    print_every: int = 5

    pretrained_ckpt_path: str = "/mnt/tos/LargeScaleScalingLawResults/LargeScaleScalingLawResults/checkpoints/pretrain_checkpoint_data010_epoch1.pt"
    save_path: str = "/mnt/tos/LargeScaleScalingLawResults/LargeScaleScalingLawResults/ADHD_cls_results/downstream_finetune.pt"

    pretrained_ckpt_list: list = field(default_factory=lambda: [
        {
            "name": "data010",
            "path": "/mnt/tos/LargeScaleScalingLawResults/LargeScaleScalingLawResults/checkpoints/pretrain_checkpoint_data010_epoch1.pt",
            "data_fraction": 0.10,
        },
        {
            "name": "data020",
            "path": "/mnt/tos/LargeScaleScalingLawResults/LargeScaleScalingLawResults/checkpoints/pretrain_checkpoint_data020_epoch1.pt",
            "data_fraction": 0.20,
        },
        {
            "name": "data030",
            "path": "/mnt/tos/LargeScaleScalingLawResults/LargeScaleScalingLawResults/checkpoints/pretrain_checkpoint_data030_epoch1.pt",
            "data_fraction": 0.30,
        },
        {
            "name": "data050",
            "path": "/mnt/tos/LargeScaleScalingLawResults/LargeScaleScalingLawResults/checkpoints/pretrain_checkpoint_data050_epoch1.pt",
            "data_fraction": 0.50,
        },
        {
            "name": "data100",
            "path": "/mnt/tos/LargeScaleScalingLawResults/LargeScaleScalingLawResults/checkpoints/pretrain_checkpoint_data100_epoch1.pt",
            "data_fraction": 1.00,
        },
    ])

    scaling_result_csv: str = "/mnt/tos/LargeScaleScalingLawResults/LargeScaleScalingLawResults/results/downstream_scaling_results.csv"

    num_classes: int = 2

    mode: str = "linear_probe"
    use_mlp_head: bool = False
    mlp_hidden_dim: int = 2048
    head_dropout: float = 0.2

    metric_for_best: str = "val_acc"

    train_fraction: float = 0.8



@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)

