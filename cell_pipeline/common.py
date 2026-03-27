from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


@dataclass
class ImageRecord:
    path: Path
    class_name: str
    label: int
    split: str = "all"
    group_key: str = ""
    relative_path: str = ""


@dataclass
class SplitBundle:
    class_names: list[str]
    train_records: list[ImageRecord] = field(default_factory=list)
    val_records: list[ImageRecord] = field(default_factory=list)
    test_records: list[ImageRecord] = field(default_factory=list)


@dataclass
class ExperimentPaths:
    train_root: Path
    manifest_csv: Path | None = None
    test_root: Path | None = None
    test_manifest_csv: Path | None = None
    output_dir: Path = Path("output")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def save_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def discover_class_names(dataset_root: Path) -> list[str]:
    return sorted(path.name for path in dataset_root.iterdir() if path.is_dir())


def build_group_key_from_name(name: str) -> str:
    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) >= 2 and parts[-1].isdigit():
        return "_".join(parts[:-1])
    return stem


def load_grayscale_pil(path: Path) -> Image.Image:
    with Image.open(path) as image:
        image.load()
        return image.convert("L")


def estimate_padding_value(gray_image: Image.Image) -> int:
    arr = np.asarray(gray_image, dtype=np.uint8)
    patch = max(4, min(arr.shape[0], arr.shape[1]) // 16)
    corners = np.concatenate(
        [
            arr[:patch, :patch].ravel(),
            arr[:patch, -patch:].ravel(),
            arr[-patch:, :patch].ravel(),
            arr[-patch:, -patch:].ravel(),
        ]
    )
    return int(np.median(corners))


def resize_and_pad_to_square(gray_image: Image.Image, image_size: int) -> Image.Image:
    # 先按最长边缩放，再用角点中位数灰度补边到正方形，不做裁剪。
    width, height = gray_image.size
    scale = image_size / float(max(width, height))
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = gray_image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (image_size, image_size), color=estimate_padding_value(gray_image))
    offset_x = (image_size - resized_width) // 2
    offset_y = (image_size - resized_height) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def preprocess_to_numpy(path: Path, image_size: int, channels: int = 1) -> np.ndarray:
    gray = load_grayscale_pil(path)
    padded = resize_and_pad_to_square(gray, image_size=image_size)
    arr = np.asarray(padded, dtype=np.uint8)
    if channels == 1:
        return arr
    if channels == 3:
        return np.repeat(arr[..., None], 3, axis=2)
    raise ValueError("channels 只支持 1 或 3。")


def sample_mean_std(records: Iterable[ImageRecord], image_size: int, sample_size: int = 512) -> tuple[float, float]:
    records = list(records)
    if not records:
        return 0.5, 0.25

    selected = records[: min(sample_size, len(records))]
    values = []
    for record in selected:
        arr = preprocess_to_numpy(record.path, image_size=image_size, channels=1).astype(np.float32) / 255.0
        values.append(arr)

    stacked = np.stack(values, axis=0)
    mean = float(stacked.mean())
    std = float(stacked.std())
    if std < 1e-6:
        std = 0.25
    return mean, std
