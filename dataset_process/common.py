from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class DatasetRecord:
    src_path: Path
    class_name: str
    label: int
    group_key: str
    relative_path: str


def timestamp_string() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def reset_dir(path: Path) -> Path:
    """清空并重建目录，适合脚本的默认输出目录。"""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def discover_classes(dataset_root: Path) -> List[str]:
    return sorted(path.name for path in dataset_root.iterdir() if path.is_dir())


def iter_class_image_paths(dataset_root: Path) -> Iterable[tuple[str, Path]]:
    for class_name in discover_classes(dataset_root):
        class_dir = dataset_root / class_name
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                yield class_name, path


def build_group_key(path: Path) -> str:
    # 文件名末尾若是“_数字”，视为同一来源图像的不同切片/重复采样。
    parts = path.stem.split("_")
    if len(parts) >= 2 and parts[-1].isdigit():
        return "_".join(parts[:-1])
    return path.stem


def file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_grayscale_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        image.load()
        return image.convert("L")


def compute_image_metrics(gray_image: Image.Image) -> dict[str, float]:
    arr = np.asarray(gray_image, dtype=np.float32)
    gx = np.diff(arr, axis=1)
    gy = np.diff(arr, axis=0)
    sharpness = float((gx.var() + gy.var()) / 2.0)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "sharpness": sharpness,
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
    }


def estimate_padding_value(gray_image: Image.Image) -> int:
    # 用四个角的中位数做补边灰度，避免补纯黑边引入明显伪特征。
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
    # 先按最长边缩放，再居中补边到正方形，不做裁剪。
    width, height = gray_image.size
    scale = image_size / float(max(width, height))
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = gray_image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    pad_value = estimate_padding_value(gray_image)
    canvas = Image.new("L", (image_size, image_size), color=pad_value)
    offset_x = (image_size - resized_width) // 2
    offset_y = (image_size - resized_height) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def preprocess_image_to_array(path: Path, image_size: int, channels: int = 1) -> np.ndarray:
    gray_image = load_grayscale_image(path)
    processed = resize_and_pad_to_square(gray_image, image_size)
    arr = np.asarray(processed, dtype=np.uint8)
    if channels == 1:
        return arr
    if channels == 3:
        return np.repeat(arr[..., None], 3, axis=2)
    raise ValueError("channels must be 1 or 3")


def safe_stem_hash(text: str) -> int:
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(text))


def select_group_subset(
    group_to_count: Dict[str, int],
    target_ratio: float,
    seed: int,
    trials: int = 2048,
) -> set[str]:
    # 以“组”为单位近似抽取验证集，避免同源样本同时落入训练和验证集合。
    items = list(group_to_count.items())
    if len(items) <= 1:
        return set()

    total_count = sum(count for _, count in items)
    target_count = max(1, int(round(total_count * target_ratio)))
    count_lookup = dict(items)
    rng = random.Random(seed)
    best_groups: list[str] = []
    best_diff: int | None = None

    for trial_idx in range(trials):
        shuffled = items[:]
        rng.shuffle(shuffled)
        chosen: list[str] = []
        chosen_count = 0
        for group_key, count in shuffled:
            if chosen_count < target_count:
                chosen.append(group_key)
                chosen_count += count

        candidates: list[tuple[list[str], int]] = []
        if chosen:
            candidates.append((chosen, chosen_count))
            last_group = chosen[-1]
            without_last_count = chosen_count - count_lookup[last_group]
            if without_last_count > 0:
                candidates.append((chosen[:-1], without_last_count))

        for group_keys, count in candidates:
            train_count = total_count - count
            if not group_keys or count <= 0 or train_count <= 0:
                continue
            diff = abs(count - target_count)
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_groups = group_keys[:]

        if best_diff == 0 and trial_idx >= 128:
            break

    return set(best_groups)


def collect_dataset_records(dataset_root: Path) -> tuple[list[DatasetRecord], list[str]]:
    class_names = discover_classes(dataset_root)
    label_map = {class_name: idx for idx, class_name in enumerate(class_names)}
    records: list[DatasetRecord] = []
    for class_name, path in iter_class_image_paths(dataset_root):
        records.append(
            DatasetRecord(
                src_path=path,
                class_name=class_name,
                label=label_map[class_name],
                group_key=build_group_key(path),
                relative_path=path.relative_to(dataset_root).as_posix(),
            )
        )
    return records, class_names


def to_json_file(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def default_output_dir(base_dir: Path, prefix: str) -> Path:
    return base_dir / "output" / f"{prefix}_{timestamp_string()}"


def summarize_groups(records: Sequence[DatasetRecord]) -> dict[str, dict[str, int]]:
    output: dict[str, dict[str, int]] = defaultdict(dict)
    group_counter: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for record in records:
        group_counter[record.class_name][record.group_key] += 1

    for class_name, groups in group_counter.items():
        values = list(groups.values())
        output[class_name] = {
            "group_count": len(values),
            "max_group_size": max(values) if values else 0,
            "min_group_size": min(values) if values else 0,
        }
    return output
