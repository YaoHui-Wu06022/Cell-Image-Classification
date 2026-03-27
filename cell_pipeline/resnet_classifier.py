from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .common import ExperimentPaths
from .timm_finetune import evaluate_saved_timm_model, run_timm_finetune


@dataclass
class ResNetConfig:
    paths: ExperimentPaths
    output_dir: Path
    model_name: str = "resnet50"
    image_size: int = 224
    in_chans: int = 3
    pretrained: bool = True
    batch_size: int = 32
    num_workers: int = 2
    epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    early_stop_patience: int = 5
    seed: int = 42
    use_weighted_ce: bool = True


def run_resnet_experiment(config: ResNetConfig) -> dict:
    return run_timm_finetune(config=config, task_name="ResNet50")


def evaluate_saved_resnet_model(
    paths: ExperimentPaths,
    checkpoint_path: Path,
    output_dir: Path,
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
) -> dict:
    return evaluate_saved_timm_model(
        paths=paths,
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        task_name="ResNet50",
    )
