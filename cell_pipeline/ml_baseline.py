from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .common import ExperimentPaths, ensure_dir, preprocess_to_numpy, save_json, set_seed
from .data_utils import build_split_bundle
from .evaluation import export_classification_results

FEATURE_CACHE_VERSION = "ml_feature_cache_v1"
SUPPORTED_ML_MODELS = ("svm", "logreg", "random_forest")


@dataclass
class MLBaselineConfig:
    paths: ExperimentPaths
    output_dir: Path
    image_size: int = 224
    seed: int = 42
    model_name: str = "svm"
    refit_with_train_val: bool = False
    hog_pixels_per_cell: tuple[int, int] = (16, 16)
    hog_cells_per_block: tuple[int, int] = (2, 2)
    cache_dir: Path | None = None


def _require_skimage():
    try:
        from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
    except ImportError as exc:
        raise ImportError("机器学习基线依赖 scikit-image。请先在 Colab 中安装该依赖。") from exc
    return hog, local_binary_pattern, graycomatrix, graycoprops


def _progress_iter(iterable, desc: str, total: int | None = None):
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, desc=desc, total=total, leave=False)


def _resolve_feature_cache_root(config: MLBaselineConfig) -> Path:
    if config.cache_dir is not None:
        return ensure_dir(config.cache_dir)
    return ensure_dir(config.output_dir / "_feature_cache")


def _feature_cache_key(records, config: MLBaselineConfig, cache_tag: str) -> str:
    hasher = hashlib.md5()
    hasher.update(FEATURE_CACHE_VERSION.encode("utf-8"))
    hasher.update(str(cache_tag).encode("utf-8"))
    hasher.update(str(config.image_size).encode("utf-8"))
    hasher.update(str(config.hog_pixels_per_cell).encode("utf-8"))
    hasher.update(str(config.hog_cells_per_block).encode("utf-8"))

    for record in records:
        path = record.path.resolve()
        stat = path.stat()
        hasher.update(str(path).encode("utf-8"))
        hasher.update(str(stat.st_size).encode("utf-8"))
        hasher.update(str(stat.st_mtime_ns).encode("utf-8"))
        hasher.update(str(record.class_name).encode("utf-8"))
        hasher.update(str(record.label).encode("utf-8"))

    return hasher.hexdigest()


def _feature_cache_path(records, config: MLBaselineConfig, cache_tag: str) -> Path:
    cache_key = _feature_cache_key(records, config=config, cache_tag=cache_tag)
    return _resolve_feature_cache_root(config) / f"{cache_tag}_{cache_key}.npz"


def _load_feature_cache(cache_path: Path) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    if not cache_path.exists():
        return None

    with np.load(cache_path, allow_pickle=True) as payload:
        features = payload["features"]
        labels = payload["labels"]
        paths = payload["paths"].tolist()
    print(f"已加载特征缓存：{cache_path}")
    return features, labels, paths


def _save_feature_cache(
    cache_path: Path,
    features: np.ndarray,
    labels: np.ndarray,
    paths: list[str],
    cache_tag: str,
    config: MLBaselineConfig,
) -> None:
    ensure_dir(cache_path.parent)
    metadata = {
        "cache_version": FEATURE_CACHE_VERSION,
        "cache_tag": cache_tag,
        "image_size": config.image_size,
        "hog_pixels_per_cell": list(config.hog_pixels_per_cell),
        "hog_cells_per_block": list(config.hog_cells_per_block),
        "sample_count": int(len(paths)),
    }
    np.savez_compressed(
        cache_path,
        features=features,
        labels=labels,
        paths=np.asarray(paths, dtype=object),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    print(f"已保存特征缓存：{cache_path}")


def _extract_features(
    image_array: np.ndarray,
    hog_pixels_per_cell: tuple[int, int],
    hog_cells_per_block: tuple[int, int],
) -> np.ndarray:
    hog, local_binary_pattern, graycomatrix, graycoprops = _require_skimage()

    image_u8 = image_array.astype(np.uint8)
    image_norm = image_u8.astype(np.float32) / 255.0

    hog_features = hog(
        image_norm,
        orientations=9,
        pixels_per_cell=hog_pixels_per_cell,
        cells_per_block=hog_cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
    )

    lbp = local_binary_pattern(image_u8, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10), density=True)

    glcm = graycomatrix(
        image_u8,
        distances=[1, 2],
        angles=[0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0],
        levels=256,
        symmetric=True,
        normed=True,
    )
    glcm_features = []
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        glcm_features.append(graycoprops(glcm, prop).ravel())
    glcm_features = np.concatenate(glcm_features, axis=0)

    stats = np.asarray(
        [
            image_norm.mean(),
            image_norm.std(),
            np.median(image_norm),
            np.quantile(image_norm, 0.1),
            np.quantile(image_norm, 0.25),
            np.quantile(image_norm, 0.75),
            np.quantile(image_norm, 0.9),
            image_norm.min(),
            image_norm.max(),
        ],
        dtype=np.float32,
    )

    return np.concatenate([hog_features, lbp_hist.astype(np.float32), glcm_features.astype(np.float32), stats], axis=0)


def _build_feature_matrix(
    records,
    config: MLBaselineConfig,
    desc: str,
    cache_tag: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cache_path = _feature_cache_path(records, config=config, cache_tag=cache_tag)
    cached = _load_feature_cache(cache_path)
    if cached is not None:
        return cached

    features = []
    labels = []
    paths = []
    for record in _progress_iter(records, desc=desc, total=len(records)):
        image_array = preprocess_to_numpy(record.path, image_size=config.image_size, channels=1)
        feature_vector = _extract_features(
            image_array,
            hog_pixels_per_cell=config.hog_pixels_per_cell,
            hog_cells_per_block=config.hog_cells_per_block,
        )
        features.append(feature_vector)
        labels.append(record.label)
        paths.append(str(record.path))

    feature_array = np.asarray(features, dtype=np.float32)
    label_array = np.asarray(labels, dtype=np.int64)
    _save_feature_cache(
        cache_path=cache_path,
        features=feature_array,
        labels=label_array,
        paths=paths,
        cache_tag=cache_tag,
        config=config,
    )
    return feature_array, label_array, paths


def _build_model(model_name: str, seed: int):
    if model_name == "svm":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", SVC(C=5.0, kernel="rbf", gamma="scale", class_weight="balanced")),
            ]
        )
    if model_name == "logreg":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=3000, class_weight="balanced", n_jobs=None)),
            ]
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"不支持的机器学习模型：{model_name}。可选值为 {', '.join(SUPPORTED_ML_MODELS)}。")


def run_ml_baselines(config: MLBaselineConfig) -> dict:
    set_seed(config.seed)
    ensure_dir(config.output_dir)

    bundle = build_split_bundle(
        train_root=config.paths.train_root,
        manifest_csv=config.paths.manifest_csv,
        test_root=config.paths.test_root,
        test_manifest_csv=config.paths.test_manifest_csv,
    )

    if not bundle.train_records:
        raise ValueError("机器学习基线至少需要 train_records。请提供训练集或有效的 train/val manifest。")
    if not bundle.val_records:
        raise ValueError("机器学习基线需要验证集。请先生成 8:2 的 train/val manifest。")

    x_train, y_train, train_paths = _build_feature_matrix(
        bundle.train_records,
        config,
        desc="ML train features",
        cache_tag="train",
    )
    x_val, y_val, val_paths = _build_feature_matrix(
        bundle.val_records,
        config,
        desc="ML val features",
        cache_tag="val",
    )

    model_name = config.model_name
    model_output_dir = ensure_dir(config.output_dir / model_name)
    model = _build_model(model_name=model_name, seed=config.seed)

    model.fit(x_train, y_train)
    val_pred = model.predict(x_val)
    val_macro_f1 = f1_score(y_val, val_pred, average="macro")
    val_accuracy = float((val_pred == y_val).mean())

    print(f"ML {model_name}: val_macro_f1={val_macro_f1:.4f}, val_accuracy={val_accuracy:.4f}")

    if config.refit_with_train_val:
        print("当前 ML 训练阶段固定输出 8:2 切分中的 20% 结果，已跳过 train+val 重拟合。")

    final_dir = model_output_dir / "test_result"
    summary = export_classification_results(
        y_true=y_val.tolist(),
        y_pred=val_pred.tolist(),
        sample_paths=val_paths,
        class_names=bundle.class_names,
        output_dir=final_dir,
        extra_summary={
            "stage": "validation_as_test",
            "model_name": model_name,
            "primary_metric": "macro_f1",
        },
    )

    model_path = model_output_dir / "model.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(model, handle)

    save_json(
        model_output_dir / "run_summary.json",
        {
            "config": {
                "paths": {
                    "train_root": str(config.paths.train_root),
                    "manifest_csv": str(config.paths.manifest_csv) if config.paths.manifest_csv else "",
                    "test_root": str(config.paths.test_root) if config.paths.test_root else "",
                    "test_manifest_csv": str(config.paths.test_manifest_csv) if config.paths.test_manifest_csv else "",
                    "output_dir": str(config.paths.output_dir),
                },
                "output_dir": str(config.output_dir),
                "image_size": config.image_size,
                "seed": config.seed,
                "model_name": config.model_name,
                "refit_with_train_val": config.refit_with_train_val,
                "hog_pixels_per_cell": list(config.hog_pixels_per_cell),
                "hog_cells_per_block": list(config.hog_cells_per_block),
                "primary_metric": "macro_f1",
                "model_output_dir": str(model_output_dir),
                "feature_cache_root": str(_resolve_feature_cache_root(config)),
                "feature_cache_version": FEATURE_CACHE_VERSION,
            },
            "class_names": bundle.class_names,
            "train_count": len(bundle.train_records),
            "val_count": len(bundle.val_records),
            "test_count": len(bundle.test_records),
            "model_name": model_name,
            "model_path": str(model_path),
            "val_macro_f1": val_macro_f1,
            "val_accuracy": val_accuracy,
            "test_result_source": "validation_split",
            "summary": summary,
        },
    )

    return {
        "model_name": model_name,
        "model_output_dir": model_output_dir,
        "model_path": model_path,
        "val_macro_f1": val_macro_f1,
        "val_accuracy": val_accuracy,
        "summary": summary,
    }


def prepare_ml_feature_cache(
    paths: ExperimentPaths,
    output_dir: Path,
    image_size: int = 224,
    seed: int = 42,
    hog_pixels_per_cell: tuple[int, int] = (16, 16),
    hog_cells_per_block: tuple[int, int] = (2, 2),
) -> dict:
    """
    单独预计算并保存机器学习特征缓存。
    适合在不重新训练模型的情况下，先把 train/val/test 的特征落盘。
    """
    set_seed(seed)
    ensure_dir(output_dir)

    config = MLBaselineConfig(
        paths=paths,
        output_dir=output_dir,
        image_size=image_size,
        seed=seed,
        hog_pixels_per_cell=hog_pixels_per_cell,
        hog_cells_per_block=hog_cells_per_block,
    )
    bundle = build_split_bundle(
        train_root=paths.train_root,
        manifest_csv=paths.manifest_csv,
        test_root=paths.test_root,
        test_manifest_csv=paths.test_manifest_csv,
    )

    if not bundle.train_records:
        raise ValueError("保存 ML 特征缓存至少需要 train_records。")
    if not bundle.val_records:
        raise ValueError("保存 ML 特征缓存需要验证集。请先生成 8:2 的 train/val manifest。")

    _build_feature_matrix(bundle.train_records, config, desc="ML cache train features", cache_tag="train")
    _build_feature_matrix(bundle.val_records, config, desc="ML cache val features", cache_tag="val")
    if bundle.test_records:
        _build_feature_matrix(
            bundle.test_records,
            config,
            desc="ML cache independent test features",
            cache_tag="independent_test",
        )

    cache_root = _resolve_feature_cache_root(config)
    cache_files = sorted(str(path.resolve()) for path in cache_root.glob("*.npz"))
    summary = {
        "cache_root": str(cache_root.resolve()),
        "cache_file_count": len(cache_files),
        "cache_files": cache_files,
        "class_names": bundle.class_names,
        "train_count": len(bundle.train_records),
        "val_count": len(bundle.val_records),
        "test_count": len(bundle.test_records),
    }
    save_json(output_dir / "feature_cache_summary.json", summary)
    return summary


def evaluate_saved_ml_model(
    paths: ExperimentPaths,
    model_path: Path,
    output_dir: Path,
    image_size: int = 224,
    seed: int = 42,
    hog_pixels_per_cell: tuple[int, int] = (16, 16),
    hog_cells_per_block: tuple[int, int] = (2, 2),
) -> dict:
    set_seed(seed)
    ensure_dir(output_dir)

    config = MLBaselineConfig(
        paths=paths,
        output_dir=output_dir,
        image_size=image_size,
        seed=seed,
        model_name=model_path.parent.name,
        refit_with_train_val=False,
        hog_pixels_per_cell=hog_pixels_per_cell,
        hog_cells_per_block=hog_cells_per_block,
        cache_dir=model_path.parent.parent / "_feature_cache",
    )
    bundle = build_split_bundle(
        train_root=paths.train_root,
        manifest_csv=paths.manifest_csv,
        test_root=paths.test_root,
        test_manifest_csv=paths.test_manifest_csv,
    )
    if not bundle.test_records:
        raise ValueError("机器学习独立测试评估需要 test_root。")

    with model_path.open("rb") as handle:
        model = pickle.load(handle)

    x_test, y_test, test_paths = _build_feature_matrix(
        bundle.test_records,
        config,
        desc="ML independent test features",
        cache_tag="independent_test",
    )
    y_pred = model.predict(x_test)

    summary = export_classification_results(
        y_true=y_test.tolist(),
        y_pred=y_pred.tolist(),
        sample_paths=test_paths,
        class_names=bundle.class_names,
        output_dir=output_dir,
        extra_summary={
            "stage": "independent_test",
            "primary_metric": "macro_f1",
            "model_path": str(model_path.resolve()),
        },
    )
    save_json(
        output_dir / "independent_test_summary.json",
        {
            "model_path": str(model_path.resolve()),
            "class_names": bundle.class_names,
            "test_count": len(bundle.test_records),
            "feature_cache_root": str(_resolve_feature_cache_root(config)),
            "feature_cache_version": FEATURE_CACHE_VERSION,
            "summary": summary,
        },
    )
    return summary
