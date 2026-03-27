from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from dataset_process.common import build_group_key, ensure_dir, to_json_file
    from dataset_process.settings import (
        TEST_DATASET_DIR,
        TRAIN_DATASET_DIR,
        UNPACK_TEST_INPUT_NPZ,
        UNPACK_TRAIN_INPUT_NPZ,
        WRITE_RESTORED_MANIFEST,
        choose_safe_unpack_dir,
    )
except ImportError:
    from common import build_group_key, ensure_dir, to_json_file
    from settings import (
        TEST_DATASET_DIR,
        TRAIN_DATASET_DIR,
        UNPACK_TEST_INPUT_NPZ,
        UNPACK_TRAIN_INPUT_NPZ,
        WRITE_RESTORED_MANIFEST,
        choose_safe_unpack_dir,
    )


def load_metadata(payload: np.lib.npyio.NpzFile) -> dict:
    if "metadata_json" not in payload:
        return {}
    return json.loads(str(payload["metadata_json"].item()))


def unpack_npz_to_dataset(input_path: Path, output_dir: Path | None = None, write_restored_manifest: bool = True) -> Path:
    if not input_path.exists():
        raise FileNotFoundError(f"待解包的 NPZ 文件不存在：{input_path}")

    if output_dir is None:
        source_name = input_path.stem.lower()
        if "test" in source_name:
            output_dir = choose_safe_unpack_dir(TEST_DATASET_DIR)
        else:
            output_dir = choose_safe_unpack_dir(TRAIN_DATASET_DIR)
    ensure_dir(output_dir)

    with np.load(input_path, allow_pickle=True) as payload:
        metadata = load_metadata(payload)
        pack_mode = str(payload["pack_mode"].item()) if "pack_mode" in payload else metadata.get("pack_mode", "")
        if pack_mode != "raw":
            raise ValueError(f"当前仅支持解包 raw 模式的 NPZ，收到的模式为：{pack_mode}")

        relative_paths = payload["relative_paths"]
        image_bytes = payload["image_bytes"]
        sample_class_names = payload["sample_class_names"] if "sample_class_names" in payload else None
        group_keys = payload["group_keys"] if "group_keys" in payload else None
        splits = payload["splits"] if "splits" in payload else None
        labels = payload["labels"] if "labels" in payload else None
        manifest_text = str(payload["manifest_text"].item()) if "manifest_text" in payload else ""

        restored_rows: list[dict] = []
        for index, relative_path in enumerate(relative_paths.tolist()):
            normalized_relative_path = str(relative_path).replace("\\", "/")
            dst_path = output_dir / Path(normalized_relative_path)
            ensure_dir(dst_path.parent)
            dst_path.write_bytes(image_bytes[index])

            class_name = (
                str(sample_class_names[index])
                if sample_class_names is not None
                else Path(normalized_relative_path).parts[0]
            )
            group_key = (
                str(group_keys[index])
                if group_keys is not None
                else build_group_key(Path(normalized_relative_path))
            )
            split = str(splits[index]) if splits is not None else "all"
            label = int(labels[index]) if labels is not None else -1

            restored_rows.append(
                {
                    "relative_path": normalized_relative_path,
                    "restored_path": str(dst_path.resolve()),
                    "class_name": class_name,
                    "label": label,
                    "group_key": group_key,
                    "split": split,
                }
            )

    if write_restored_manifest:
        manifest_name = metadata.get("manifest_name") or "restored_dataset_manifest.csv"
        manifest_path = output_dir / manifest_name
        if manifest_text:
            manifest_path.write_text(manifest_text, encoding="utf-8-sig")
        else:
            pd.DataFrame(restored_rows).to_csv(manifest_path, index=False, encoding="utf-8-sig")

    to_json_file(
        output_dir / "npz_unpack_summary.json",
        {
            "npz_path": str(input_path.resolve()),
            "output_root": str(output_dir.resolve()),
            "restored_image_count": len(restored_rows),
            "metadata": metadata,
        },
    )

    print(f"解包完成：{output_dir.resolve()}")
    print(f"恢复图片数：{len(restored_rows)}")
    return output_dir


def unpack_default_datasets() -> dict[str, Path]:
    outputs: dict[str, Path] = {}

    if UNPACK_TRAIN_INPUT_NPZ.exists():
        outputs["train"] = unpack_npz_to_dataset(
            input_path=UNPACK_TRAIN_INPUT_NPZ,
            output_dir=choose_safe_unpack_dir(TRAIN_DATASET_DIR),
            write_restored_manifest=WRITE_RESTORED_MANIFEST,
        )
    else:
        print(f"未找到训练集 NPZ，跳过：{UNPACK_TRAIN_INPUT_NPZ}")

    if UNPACK_TEST_INPUT_NPZ.exists():
        outputs["test"] = unpack_npz_to_dataset(
            input_path=UNPACK_TEST_INPUT_NPZ,
            output_dir=choose_safe_unpack_dir(TEST_DATASET_DIR),
            write_restored_manifest=WRITE_RESTORED_MANIFEST,
        )
    else:
        print(f"未找到测试集 NPZ，跳过：{UNPACK_TEST_INPUT_NPZ}")

    return outputs


def main() -> None:
    outputs = unpack_default_datasets()
    print("解包完成：")
    for split_name, path in outputs.items():
        print(f"  {split_name}: {path.resolve()}")


if __name__ == "__main__":
    main()
