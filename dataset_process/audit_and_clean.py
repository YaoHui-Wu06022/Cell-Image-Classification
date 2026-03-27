from __future__ import annotations

import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

try:
    from dataset_process.common import (
        build_group_key,
        compute_image_metrics,
        discover_classes,
        ensure_dir,
        file_md5,
        iter_class_image_paths,
        load_grayscale_image,
        reset_dir,
        summarize_groups,
        to_json_file,
    )
    from dataset_process.settings import (
        AUDIT_TEST_OUTPUT_DIR,
        AUDIT_TRAIN_OUTPUT_DIR,
        MEAN_HIGH_THRESHOLD,
        MEAN_LOW_THRESHOLD,
        SHARPNESS_THRESHOLD,
        SKIP_CLEANED_COPY,
        STD_THRESHOLD,
        TEST_DATASET_DIR,
        TRAIN_DATASET_DIR,
    )
except ImportError:
    from common import (
        build_group_key,
        compute_image_metrics,
        discover_classes,
        ensure_dir,
        file_md5,
        iter_class_image_paths,
        load_grayscale_image,
        reset_dir,
        summarize_groups,
        to_json_file,
    )
    from settings import (
        AUDIT_TEST_OUTPUT_DIR,
        AUDIT_TRAIN_OUTPUT_DIR,
        MEAN_HIGH_THRESHOLD,
        MEAN_LOW_THRESHOLD,
        SHARPNESS_THRESHOLD,
        SKIP_CLEANED_COPY,
        STD_THRESHOLD,
        TEST_DATASET_DIR,
        TRAIN_DATASET_DIR,
    )


@dataclass
class GroupSummaryRecord:
    class_name: str
    group_key: str


def make_low_quality_flags(
    record: dict,
    std_threshold: float,
    sharpness_threshold: float,
    mean_low_threshold: float,
    mean_high_threshold: float,
) -> list[str]:
    flags: list[str] = []
    if record["mean"] < mean_low_threshold:
        flags.append("mean_lt_threshold")
    if record["mean"] > mean_high_threshold:
        flags.append("mean_gt_threshold")
    if record["std"] < std_threshold:
        flags.append("std_lt_threshold")
    if record["sharpness"] < sharpness_threshold:
        flags.append("sharpness_lt_threshold")
    return flags


def audit_and_clean_dataset(
    src: Path,
    output_root: Path,
    std_threshold: float = STD_THRESHOLD,
    sharpness_threshold: float = SHARPNESS_THRESHOLD,
    mean_low_threshold: float = MEAN_LOW_THRESHOLD,
    mean_high_threshold: float = MEAN_HIGH_THRESHOLD,
    skip_cleaned_copy: bool = SKIP_CLEANED_COPY,
) -> Path:
    reset_dir(output_root)
    class_names = discover_classes(src)
    label_map = {class_name: idx for idx, class_name in enumerate(class_names)}

    records: list[dict] = []
    hash_to_indices: dict[str, list[int]] = defaultdict(list)

    for class_name, path in iter_class_image_paths(src):
        record = {
            "src_path": str(path.resolve()),
            "relative_path": path.relative_to(src).as_posix(),
            "class_name": class_name,
            "label": label_map[class_name],
            "group_key": build_group_key(path),
            "file_size_bytes": path.stat().st_size,
            "md5": "",
            "width": None,
            "height": None,
            "mean": None,
            "std": None,
            "sharpness": None,
            "is_corrupted": False,
            "corruption_error": "",
            "is_exact_duplicate": False,
            "duplicate_group_size": 1,
            "duplicate_keep": True,
            "duplicate_reason": "",
            "is_low_quality": False,
            "low_quality_flags": "",
            "hard_clean_keep": True,
            "hard_clean_reason": "keep",
        }

        try:
            record["md5"] = file_md5(path)
            gray_image = load_grayscale_image(path)
            record.update(compute_image_metrics(gray_image))
            hash_to_indices[record["md5"]].append(len(records))
        except Exception as exc:
            record["is_corrupted"] = True
            record["duplicate_keep"] = False
            record["hard_clean_keep"] = False
            record["hard_clean_reason"] = "corrupted"
            record["corruption_error"] = str(exc)

        records.append(record)

    duplicate_rows: list[dict] = []
    for md5_value, indices in hash_to_indices.items():
        if len(indices) == 1:
            continue

        duplicate_records = [records[idx] for idx in indices]
        duplicate_records_sorted = sorted(duplicate_records, key=lambda item: item["src_path"])
        class_set = {record["class_name"] for record in duplicate_records_sorted}
        cross_class_conflict = len(class_set) > 1
        kept_path = duplicate_records_sorted[0]["src_path"]
        removed_paths: list[str] = []

        for record in duplicate_records_sorted:
            record["is_exact_duplicate"] = True
            record["duplicate_group_size"] = len(indices)

        if cross_class_conflict:
            for record in duplicate_records_sorted:
                record["duplicate_keep"] = True
                record["duplicate_reason"] = "cross_class_duplicate_conflict"
        else:
            for index, record in enumerate(duplicate_records_sorted):
                keep_first = index == 0
                record["duplicate_keep"] = keep_first
                record["duplicate_reason"] = "keep_first_copy" if keep_first else "duplicate_md5"
                if not keep_first:
                    record["hard_clean_keep"] = False
                    record["hard_clean_reason"] = "duplicate_md5"
                    removed_paths.append(record["src_path"])

        duplicate_rows.append(
            {
                "md5": md5_value,
                "count": len(indices),
                "class_names": "|".join(sorted(class_set)),
                "cross_class_conflict": cross_class_conflict,
                "kept_path": kept_path,
                "removed_paths": "|".join(removed_paths),
            }
        )

    for record in records:
        if record["is_corrupted"]:
            continue
        flags = make_low_quality_flags(
            record=record,
            std_threshold=std_threshold,
            sharpness_threshold=sharpness_threshold,
            mean_low_threshold=mean_low_threshold,
            mean_high_threshold=mean_high_threshold,
        )
        record["is_low_quality"] = bool(flags)
        record["low_quality_flags"] = "|".join(flags)

    cleaned_dataset_root = output_root / "cleaned_dataset"
    clean_actions: list[dict] = []
    if not skip_cleaned_copy:
        ensure_dir(cleaned_dataset_root)

    for record in records:
        dst_path = ""
        if record["hard_clean_keep"] and not skip_cleaned_copy:
            dst = cleaned_dataset_root / record["relative_path"]
            ensure_dir(dst.parent)
            shutil.copy2(record["src_path"], dst)
            dst_path = str(dst.resolve())

        clean_actions.append(
            {
                "src_path": record["src_path"],
                "dst_path": dst_path,
                "class_name": record["class_name"],
                "label": record["label"],
                "group_key": record["group_key"],
                "action": "keep" if record["hard_clean_keep"] else "remove",
                "reason": record["hard_clean_reason"],
                "is_low_quality": record["is_low_quality"],
                "low_quality_flags": record["low_quality_flags"],
            }
        )

    records_df = pd.DataFrame(records)
    clean_actions_df = pd.DataFrame(clean_actions)
    duplicates_df = pd.DataFrame(duplicate_rows)
    corrupted_df = records_df.loc[records_df["is_corrupted"]].copy()
    low_quality_df = records_df.loc[records_df["is_low_quality"]].copy()

    clean_actions_df.to_csv(output_root / "clean_actions.csv", index=False, encoding="utf-8-sig")
    duplicates_df.to_csv(output_root / "exact_duplicates.csv", index=False, encoding="utf-8-sig")
    corrupted_df.to_csv(output_root / "corrupted_images.csv", index=False, encoding="utf-8-sig")
    low_quality_df.to_csv(output_root / "low_quality_candidates.csv", index=False, encoding="utf-8-sig")

    kept_records = [record for record in records if record["hard_clean_keep"]]
    group_records = [GroupSummaryRecord(class_name=record["class_name"], group_key=record["group_key"]) for record in records]

    kept_class_distribution = pd.DataFrame(kept_records).groupby("class_name").size().to_dict() if kept_records else {}
    summary = {
        "source_root": str(src.resolve()),
        "output_root": str(output_root.resolve()),
        "cleaned_dataset_root": str(cleaned_dataset_root.resolve()) if not skip_cleaned_copy else "",
        "class_names": class_names,
        "raw_image_count": len(records),
        "kept_image_count": len(kept_records),
        "removed_image_count": len(records) - len(kept_records),
        "corrupted_image_count": int(records_df["is_corrupted"].sum()),
        "removed_exact_duplicate_count": int((records_df["is_exact_duplicate"] & ~records_df["duplicate_keep"]).sum()),
        "cross_class_duplicate_conflict_groups": int(duplicates_df["cross_class_conflict"].sum()) if not duplicates_df.empty else 0,
        "low_quality_candidate_count": int(records_df["is_low_quality"].sum()),
        "thresholds": {
            "mean_low_threshold": mean_low_threshold,
            "mean_high_threshold": mean_high_threshold,
            "std_threshold": std_threshold,
            "sharpness_threshold": sharpness_threshold,
        },
        "class_distribution_raw": records_df.groupby("class_name").size().to_dict(),
        "class_distribution_kept": kept_class_distribution,
        "group_summary_raw": summarize_groups(group_records),
        "notes": {
            "hard_cleaning": "损坏文件和同类别内的精确 MD5 重复图会从 cleaned_dataset 中移除。",
            "soft_cleaning": "低质量候选图仅在 CSV 中打标，不会从 cleaned_dataset 中删除。",
        },
    }
    to_json_file(output_root / "audit_summary.json", summary)

    print(f"审计完成：{output_root.resolve()}")
    print(f"原始图像数：{len(records)} | 保留：{len(kept_records)} | 移除：{len(records) - len(kept_records)}")
    print(f"低质量候选图：{int(records_df['is_low_quality'].sum())}")
    return output_root


def audit_default_datasets() -> dict[str, Path]:
    outputs: dict[str, Path] = {}

    if TRAIN_DATASET_DIR.exists():
        outputs["train"] = audit_and_clean_dataset(
            src=TRAIN_DATASET_DIR,
            output_root=AUDIT_TRAIN_OUTPUT_DIR,
        )
    else:
        print(f"未找到训练集目录，跳过：{TRAIN_DATASET_DIR}")

    if TEST_DATASET_DIR.exists():
        outputs["test"] = audit_and_clean_dataset(
            src=TEST_DATASET_DIR,
            output_root=AUDIT_TEST_OUTPUT_DIR,
        )
    else:
        print(f"未找到测试集目录，跳过：{TEST_DATASET_DIR}")

    return outputs


def main() -> None:
    outputs = audit_default_datasets()
    print("审计输出：")
    for split_name, path in outputs.items():
        print(f"  {split_name}: {path.resolve()}")


if __name__ == "__main__":
    main()
