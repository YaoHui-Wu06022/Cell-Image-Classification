from __future__ import annotations

from pathlib import Path

import pandas as pd

from .common import ImageRecord, SplitBundle, build_group_key_from_name, discover_class_names

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _resolve_path_from_row(dataset_root: Path, row: dict) -> Path:
    candidates: list[Path] = []

    for key in ("relative_path", "processed_relative_path"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            candidates.append(dataset_root / value)

    for key in ("restored_path", "processed_path", "src_path"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            candidates.append(Path(value))

    class_name = row.get("class_name")
    src_path = row.get("src_path")
    if class_name and isinstance(src_path, str) and src_path.strip():
        candidates.append(dataset_root / class_name / Path(src_path).name)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(f"无法从 manifest 中定位图像文件：{row}")


def _records_from_dataset_root(dataset_root: Path, split: str) -> tuple[list[ImageRecord], list[str]]:
    class_names = discover_class_names(dataset_root)
    label_map = {class_name: idx for idx, class_name in enumerate(class_names)}
    records: list[ImageRecord] = []
    for class_name in class_names:
        class_dir = dataset_root / class_name
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append(
                    ImageRecord(
                        path=path.resolve(),
                        class_name=class_name,
                        label=label_map[class_name],
                        split=split,
                        group_key=build_group_key_from_name(path.name),
                        relative_path=path.relative_to(dataset_root).as_posix(),
                    )
                )
    return records, class_names


def load_records_from_manifest(dataset_root: Path, manifest_csv: Path) -> tuple[list[ImageRecord], list[str]]:
    manifest_df = pd.read_csv(manifest_csv)

    if "class_name" in manifest_df.columns:
        class_names = sorted(manifest_df["class_name"].dropna().astype(str).unique().tolist())
    else:
        class_names = discover_class_names(dataset_root)
    label_map = {class_name: idx for idx, class_name in enumerate(class_names)}

    records: list[ImageRecord] = []
    for row in manifest_df.to_dict("records"):
        class_name = str(row.get("class_name") or "")
        path = _resolve_path_from_row(dataset_root, row)
        label = int(row["label"]) if "label" in row and pd.notna(row["label"]) else label_map[class_name]
        split = str(row.get("split", "all"))
        group_key = str(row.get("group_key") or build_group_key_from_name(path.name))
        relative_path = str(row.get("relative_path") or path.relative_to(dataset_root).as_posix())

        records.append(
            ImageRecord(
                path=path,
                class_name=class_name,
                label=label,
                split=split,
                group_key=group_key,
                relative_path=relative_path.replace("\\", "/"),
            )
        )
    return records, class_names


def _split_records(records: list[ImageRecord]) -> tuple[list[ImageRecord], list[ImageRecord], list[ImageRecord]]:
    train_records = [record for record in records if record.split == "train"]
    val_records = [record for record in records if record.split == "val"]
    test_records = [record for record in records if record.split == "test"]
    return train_records, val_records, test_records


def _ensure_known_classes(records: list[ImageRecord], label_map: dict[str, int], dataset_name: str) -> None:
    unknown_classes = sorted({record.class_name for record in records if record.class_name not in label_map})
    if unknown_classes:
        raise ValueError(
            f"{dataset_name} 中发现训练集没有的类别：{unknown_classes}。"
            "请先移除这些类别，或保证训练集和测试集的类别空间一致。"
        )


def _relabel_records(records: list[ImageRecord], label_map: dict[str, int]) -> None:
    for record in records:
        record.label = label_map[record.class_name]


def build_split_bundle(
    train_root: Path,
    manifest_csv: Path | None = None,
    test_root: Path | None = None,
    test_manifest_csv: Path | None = None,
) -> SplitBundle:
    if manifest_csv and manifest_csv.exists():
        all_records, train_class_names = load_records_from_manifest(train_root, manifest_csv)
        train_records, val_records, manifest_test_records = _split_records(all_records)
        # 如果 manifest 只是解包后自动恢复的“全量清单”，split 往往全是 all。
        # 这种情况下把它当作未切分数据集处理，避免误判为“没有训练集”。
        if not train_records and not val_records and not manifest_test_records:
            train_records = all_records
    else:
        all_records, train_class_names = _records_from_dataset_root(train_root, split="all")
        train_records, val_records, manifest_test_records = all_records, [], []

    label_map = {class_name: idx for idx, class_name in enumerate(train_class_names)}
    _ensure_known_classes(train_records + val_records + manifest_test_records, label_map, "训练数据")

    if test_root:
        if test_manifest_csv and test_manifest_csv.exists():
            test_records, _ = load_records_from_manifest(test_root, test_manifest_csv)
        else:
            test_records, _ = _records_from_dataset_root(test_root, split="test")
        _ensure_known_classes(test_records, label_map, "测试数据")
    elif manifest_test_records:
        test_records = manifest_test_records
    else:
        test_records = val_records

    _relabel_records(train_records + val_records + test_records, label_map)

    return SplitBundle(
        class_names=train_class_names,
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
    )
