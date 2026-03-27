from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from dataset_process.common import build_group_key, collect_dataset_records, discover_classes, ensure_dir
    from dataset_process.settings import (
        PACK_MANIFEST_PATH,
        PACK_TEST_OUTPUT_NPZ,
        PACK_TEST_SOURCE_DIR,
        PACK_TRAIN_OUTPUT_NPZ,
        PACK_TRAIN_SOURCE_DIR,
    )
except ImportError:
    from common import build_group_key, collect_dataset_records, discover_classes, ensure_dir
    from settings import (
        PACK_MANIFEST_PATH,
        PACK_TEST_OUTPUT_NPZ,
        PACK_TEST_SOURCE_DIR,
        PACK_TRAIN_OUTPUT_NPZ,
        PACK_TRAIN_SOURCE_DIR,
    )


def resolve_relative_path(src_root: Path, record: dict) -> str:
    if record.get("relative_path"):
        return str(record["relative_path"]).replace("\\", "/")

    src_path = Path(record["src_path"]).resolve()
    try:
        return src_path.relative_to(src_root.resolve()).as_posix()
    except ValueError as exc:
        class_name = record.get("class_name")
        if class_name:
            return (Path(class_name) / src_path.name).as_posix()
        raise ValueError(f"文件不在数据集根目录下，无法计算相对路径：{src_path}") from exc


def collect_records_from_manifest(src_root: Path, manifest_path: Path, class_names: list[str]) -> list[dict]:
    manifest_df = pd.read_csv(manifest_path)
    label_map = {class_name: idx for idx, class_name in enumerate(class_names)}
    records: list[dict] = []

    for row in manifest_df.to_dict("records"):
        src_path_value = row.get("src_path")
        if not src_path_value:
            raise ValueError("manifest 中缺少 src_path 列，无法回溯原始图片。")

        src_path = Path(src_path_value).resolve()
        relative_path = resolve_relative_path(src_root, row)
        class_name = str(row.get("class_name") or Path(relative_path).parts[0])
        label = int(row["label"]) if "label" in row and not pd.isna(row["label"]) else label_map[class_name]
        group_key = str(row.get("group_key") or build_group_key(Path(relative_path)))
        split = str(row.get("split") or "all")

        records.append(
            {
                "src_path": src_path,
                "relative_path": relative_path,
                "class_name": class_name,
                "label": label,
                "group_key": group_key,
                "split": split,
            }
        )

    return records


def collect_records_from_dataset(src_root: Path) -> tuple[list[dict], list[str]]:
    dataset_records, class_names = collect_dataset_records(src_root)
    records = [
        {
            "src_path": record.src_path.resolve(),
            "relative_path": record.relative_path,
            "class_name": record.class_name,
            "label": record.label,
            "group_key": record.group_key,
            "split": "all",
        }
        for record in dataset_records
    ]
    return records, class_names


def pack_dataset_to_npz(src: Path, output: Path, manifest: Path | None = None) -> Path:
    ensure_dir(output.parent)
    if not src.exists():
        raise FileNotFoundError(f"打包源目录不存在：{src}")

    class_names = discover_classes(src)
    if manifest and manifest.exists():
        records = collect_records_from_manifest(src, manifest, class_names)
    else:
        records, class_names = collect_records_from_dataset(src)
        manifest = None

    image_bytes = np.empty((len(records),), dtype=object)
    relative_paths: list[str] = []
    sample_class_names: list[str] = []
    group_keys: list[str] = []
    splits: list[str] = []
    labels = np.empty((len(records),), dtype=np.int64)

    for index, record in enumerate(records):
        src_path = Path(record["src_path"])
        image_bytes[index] = src_path.read_bytes()
        relative_paths.append(str(record["relative_path"]).replace("\\", "/"))
        sample_class_names.append(str(record["class_name"]))
        group_keys.append(str(record["group_key"]))
        splits.append(str(record["split"]))
        labels[index] = int(record["label"])

    manifest_text = ""
    manifest_name = ""
    if manifest is not None:
        manifest_text = manifest.read_text(encoding="utf-8-sig")
        manifest_name = manifest.name

    metadata = {
        "pack_mode": "raw",
        "source_root": str(src.resolve()),
        "manifest_path": str(manifest.resolve()) if manifest is not None else "",
        "manifest_name": manifest_name,
        "image_count": len(records),
        "notes": "image_bytes 保存原始文件字节流，解包后可无损恢复原始图片。",
    }

    payload = {
        "pack_mode": np.asarray("raw"),
        "image_bytes": image_bytes,
        "relative_paths": np.asarray(relative_paths, dtype=object),
        "sample_class_names": np.asarray(sample_class_names, dtype=object),
        "group_keys": np.asarray(group_keys, dtype=object),
        "splits": np.asarray(splits, dtype=object),
        "labels": labels,
        "class_names": np.asarray(class_names, dtype=object),
        "manifest_text": np.asarray(manifest_text),
        "metadata_json": np.asarray(json.dumps(metadata, ensure_ascii=False)),
    }

    np.savez_compressed(output, **payload)
    print(f"NPZ 已保存：{output.resolve()}")
    print(f"打包源目录：{src.resolve()}")
    print(f"打包图片数：{len(records)}")
    return output


def pack_default_datasets() -> dict[str, Path]:
    outputs: dict[str, Path] = {}

    outputs["train"] = pack_dataset_to_npz(
        src=PACK_TRAIN_SOURCE_DIR,
        output=PACK_TRAIN_OUTPUT_NPZ,
        manifest=PACK_MANIFEST_PATH if PACK_MANIFEST_PATH.exists() else None,
    )

    if PACK_TEST_SOURCE_DIR.exists():
        outputs["test"] = pack_dataset_to_npz(
            src=PACK_TEST_SOURCE_DIR,
            output=PACK_TEST_OUTPUT_NPZ,
            manifest=None,
        )
    else:
        print(f"未找到测试集目录，跳过：{PACK_TEST_SOURCE_DIR}")

    return outputs


def main() -> None:
    outputs = pack_default_datasets()
    print("打包完成：")
    for split_name, path in outputs.items():
        print(f"  {split_name}: {path.resolve()}")


if __name__ == "__main__":
    main()
