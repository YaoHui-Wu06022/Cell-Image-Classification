from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

try:
    from dataset_process.common import (
        DatasetRecord,
        collect_dataset_records,
        ensure_dir,
        preprocess_image_to_array,
        reset_dir,
        safe_stem_hash,
        select_group_subset,
        to_json_file,
    )
    from dataset_process.settings import (
        CHANNELS,
        IMAGE_FORMAT,
        IMAGE_SIZE,
        SEED,
        SKIP_WRITE_IMAGES,
        SPLIT_OUTPUT_DIR,
        SPLIT_SOURCE_DIR,
        TRAIN_RATIO,
    )
except ImportError:
    from common import (
        DatasetRecord,
        collect_dataset_records,
        ensure_dir,
        preprocess_image_to_array,
        reset_dir,
        safe_stem_hash,
        select_group_subset,
        to_json_file,
    )
    from settings import (
        CHANNELS,
        IMAGE_FORMAT,
        IMAGE_SIZE,
        SEED,
        SKIP_WRITE_IMAGES,
        SPLIT_OUTPUT_DIR,
        SPLIT_SOURCE_DIR,
        TRAIN_RATIO,
    )


def save_array_as_image(arr, dst_path: Path, channels: int, image_format: str) -> None:
    ensure_dir(dst_path.parent)
    if channels == 1:
        image = Image.fromarray(arr, mode="L")
    else:
        image = Image.fromarray(arr, mode="RGB")

    if image_format == "png":
        image.save(dst_path, format="PNG")
    else:
        image.save(dst_path, format="JPEG", quality=95, subsampling=0)


def split_and_preprocess_dataset(
    src: Path,
    output_root: Path,
    train_ratio: float = TRAIN_RATIO,
    image_size: int = IMAGE_SIZE,
    channels: int = CHANNELS,
    seed: int = SEED,
    image_format: str = IMAGE_FORMAT,
    skip_write_images: bool = SKIP_WRITE_IMAGES,
) -> Path:
    if not src.exists():
        raise FileNotFoundError(f"切分输入目录不存在：{src}")

    reset_dir(output_root)

    val_ratio = 1.0 - train_ratio
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("train_ratio 必须在 0 和 1 之间。")

    records, class_names = collect_dataset_records(src)
    per_class_groups: dict[str, dict[str, list[DatasetRecord]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        per_class_groups[record.class_name][record.group_key].append(record)

    validation_groups: dict[str, set[str]] = {}
    for class_name, group_map in per_class_groups.items():
        # 每个类别内部单独按组切分，尽量保持类内 8:2，同时避免同源样本泄漏。
        group_to_count = {group_key: len(group_records) for group_key, group_records in group_map.items()}
        validation_groups[class_name] = select_group_subset(
            group_to_count=group_to_count,
            target_ratio=val_ratio,
            seed=seed + safe_stem_hash(class_name),
        )

    manifest_rows: list[dict] = []
    split_counts: dict[str, dict[str, int]] = {
        "train": {name: 0 for name in class_names},
        "val": {name: 0 for name in class_names},
    }
    image_root = output_root / f"images_square_{image_size}"

    for record in records:
        split = "val" if record.group_key in validation_groups[record.class_name] else "train"
        split_counts[split][record.class_name] += 1

        processed_path = ""
        processed_relative_path = ""
        if not skip_write_images:
            suffix = ".png" if image_format == "png" else ".jpg"
            filename = f"{record.src_path.stem}{suffix}"
            dst_path = image_root / split / record.class_name / filename
            arr = preprocess_image_to_array(record.src_path, image_size=image_size, channels=channels)
            save_array_as_image(arr, dst_path, channels=channels, image_format=image_format)
            processed_path = str(dst_path.resolve())
            processed_relative_path = dst_path.relative_to(output_root).as_posix()

        manifest_rows.append(
            {
                "src_path": str(record.src_path.resolve()),
                "relative_path": record.relative_path,
                "class_name": record.class_name,
                "label": record.label,
                "group_key": record.group_key,
                "split": split,
                "processed_path": processed_path,
                "processed_relative_path": processed_relative_path,
            }
        )

    manifest_df = pd.DataFrame(manifest_rows).sort_values(["split", "class_name", "group_key", "src_path"])
    manifest_df.to_csv(output_root / "train_val_manifest.csv", index=False, encoding="utf-8-sig")

    summary = {
        "source_root": str(src.resolve()),
        "output_root": str(output_root.resolve()),
        "image_root": str(image_root.resolve()) if not skip_write_images else "",
        "class_names": class_names,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "image_size": image_size,
        "channels": channels,
        "image_format": image_format,
        "split_counts": split_counts,
        "total_counts": {
            class_name: split_counts["train"][class_name] + split_counts["val"][class_name]
            for class_name in class_names
        },
        "preprocess_strategy": {
            "read_mode": "灰度图",
            "resize": "按最长边缩放到目标尺寸",
            "padding": "用角点中位数灰度补边到正方形",
            "channel_strategy": "如果 channels=3，则由灰度图复制成三通道",
            "crop": "不裁剪",
        },
    }
    to_json_file(output_root / "split_summary.json", summary)

    print(f"切分完成：{output_root.resolve()}")
    print(summary["split_counts"])
    return output_root


def main() -> None:
    if not SPLIT_SOURCE_DIR.exists():
        raise FileNotFoundError(f"默认切分输入目录不存在：{SPLIT_SOURCE_DIR}\n请先运行 audit_and_clean.py。")

    split_and_preprocess_dataset(
        src=SPLIT_SOURCE_DIR,
        output_root=SPLIT_OUTPUT_DIR,
        train_ratio=TRAIN_RATIO,
        image_size=IMAGE_SIZE,
        channels=CHANNELS,
        seed=SEED,
        image_format=IMAGE_FORMAT,
        skip_write_images=SKIP_WRITE_IMAGES,
    )


if __name__ == "__main__":
    main()
