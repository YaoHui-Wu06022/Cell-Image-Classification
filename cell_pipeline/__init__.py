"""面向 Colab Notebook 的细胞图像分类训练模块。"""

from .common import ExperimentPaths, SplitBundle, ensure_dir

__all__ = [
    "ExperimentPaths",
    "SplitBundle",
    "ensure_dir",
    "export_classification_results",
    "MLBaselineConfig",
    "run_ml_baselines",
    "prepare_ml_feature_cache",
    "evaluate_saved_ml_model",
    "ResNetConfig",
    "run_resnet_experiment",
    "evaluate_saved_resnet_model",
    "ViTConfig",
    "run_vit_experiment",
    "evaluate_saved_vit_model",
]


def __getattr__(name: str):
    if name == "export_classification_results":
        from .evaluation import export_classification_results

        return export_classification_results

    if name in {"MLBaselineConfig", "run_ml_baselines", "prepare_ml_feature_cache", "evaluate_saved_ml_model"}:
        from .ml_baseline import MLBaselineConfig, evaluate_saved_ml_model, prepare_ml_feature_cache, run_ml_baselines

        return {
            "MLBaselineConfig": MLBaselineConfig,
            "run_ml_baselines": run_ml_baselines,
            "prepare_ml_feature_cache": prepare_ml_feature_cache,
            "evaluate_saved_ml_model": evaluate_saved_ml_model,
        }[name]

    if name in {"ResNetConfig", "run_resnet_experiment", "evaluate_saved_resnet_model"}:
        from .resnet_classifier import ResNetConfig, evaluate_saved_resnet_model, run_resnet_experiment

        return {
            "ResNetConfig": ResNetConfig,
            "run_resnet_experiment": run_resnet_experiment,
            "evaluate_saved_resnet_model": evaluate_saved_resnet_model,
        }[name]

    if name in {"ViTConfig", "run_vit_experiment", "evaluate_saved_vit_model"}:
        from .vit_classifier import ViTConfig, evaluate_saved_vit_model, run_vit_experiment

        return {
            "ViTConfig": ViTConfig,
            "run_vit_experiment": run_vit_experiment,
            "evaluate_saved_vit_model": evaluate_saved_vit_model,
        }[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
