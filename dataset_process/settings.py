from __future__ import annotations

from pathlib import Path

DATASET_PROCESS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DATASET_PROCESS_DIR.parent
DATASET_PROCESS_OUTPUT_DIR = DATASET_PROCESS_DIR / "output"

TRAIN_DATASET_DIR = PROJECT_ROOT / "dataset_train"
TEST_DATASET_DIR = PROJECT_ROOT / "dataset_test"

# 审计与清洗默认配置
AUDIT_TRAIN_OUTPUT_DIR = DATASET_PROCESS_OUTPUT_DIR / "audit_clean_train_default"
AUDIT_TEST_OUTPUT_DIR = DATASET_PROCESS_OUTPUT_DIR / "audit_clean_test_default"
STD_THRESHOLD = 5.0
SHARPNESS_THRESHOLD = 1.8
MEAN_LOW_THRESHOLD = 70.0
MEAN_HIGH_THRESHOLD = 140.0
SKIP_CLEANED_COPY = False

# 训练集切分与方形预处理默认配置
SPLIT_SOURCE_DIR = AUDIT_TRAIN_OUTPUT_DIR / "cleaned_dataset"
SPLIT_OUTPUT_DIR = DATASET_PROCESS_OUTPUT_DIR / "split_preprocess_train_default"
TRAIN_RATIO = 0.8
IMAGE_SIZE = 224
CHANNELS = 3
IMAGE_FORMAT = "png"
SEED = 42
SKIP_WRITE_IMAGES = False

# 原始图片打包与解包默认配置
PACK_TRAIN_SOURCE_DIR = TRAIN_DATASET_DIR
PACK_TEST_SOURCE_DIR = TEST_DATASET_DIR
PACK_TRAIN_OUTPUT_NPZ = DATASET_PROCESS_OUTPUT_DIR / "dataset_train_raw.npz"
PACK_TEST_OUTPUT_NPZ = DATASET_PROCESS_OUTPUT_DIR / "dataset_test_raw.npz"
PACK_MANIFEST_PATH = SPLIT_OUTPUT_DIR / "train_val_manifest.csv"
UNPACK_TRAIN_INPUT_NPZ = PACK_TRAIN_OUTPUT_NPZ
UNPACK_TEST_INPUT_NPZ = PACK_TEST_OUTPUT_NPZ
WRITE_RESTORED_MANIFEST = True

# 输出结果压缩默认配置
ARCHIVE_ROOT_DIR = PROJECT_ROOT / "output"
ARCHIVE_SOURCE_DIR = None


def choose_safe_unpack_dir(preferred_dir: Path) -> Path:
    """
    优先解包到 preferred_dir。
    如果该目录已存在且非空，则自动改为同级的 *_restored 目录，避免覆盖本地原始数据。
    """
    if not preferred_dir.exists():
        return preferred_dir

    try:
        next(preferred_dir.iterdir())
    except StopIteration:
        return preferred_dir

    candidate = preferred_dir.with_name(f"{preferred_dir.name}_restored")
    index = 2
    while candidate.exists():
        try:
            next(candidate.iterdir())
            candidate = preferred_dir.with_name(f"{preferred_dir.name}_restored_{index}")
            index += 1
        except StopIteration:
            return candidate
    return candidate


def find_latest_directory(base_dir: Path) -> Path | None:
    """查找目录下最近修改的子目录，用于默认压缩最新结果。"""
    if not base_dir.exists():
        return None

    directories = [path for path in base_dir.rglob("*") if path.is_dir()]
    if not directories:
        return None

    return max(directories, key=lambda path: path.stat().st_mtime)
