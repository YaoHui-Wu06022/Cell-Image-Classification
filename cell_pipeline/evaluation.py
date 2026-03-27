from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from .common import ensure_dir, save_json


def _format_report_text(y_true: list[int], y_pred: list[int], class_names: list[str]) -> tuple[str, dict]:
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    lines = ["                       precision      recall    f1-score     support", ""]
    for class_name in class_names:
        row = report[class_name]
        lines.append(
            f"{class_name:<23}"
            f"{row['precision'] * 100:>12.4f}%"
            f"{row['recall'] * 100:>12.4f}%"
            f"{row['f1-score'] * 100:>12.4f}%"
            f"{int(row['support']):>12d}"
        )

    lines.append("")
    lines.append(f"{'accuracy':<47}{report['accuracy'] * 100:>12.4f}%{int(sum(report[name]['support'] for name in class_names)):>12d}")
    for avg_name in ("macro avg", "weighted avg"):
        row = report[avg_name]
        lines.append(
            f"{avg_name:<23}"
            f"{row['precision'] * 100:>12.4f}%"
            f"{row['recall'] * 100:>12.4f}%"
            f"{row['f1-score'] * 100:>12.4f}%"
            f"{int(row['support']):>12d}"
        )

    return "\n".join(lines) + "\n", report


def _save_confusion_matrix_plot(cm, class_names: list[str], output_path: Path) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    ensure_dir(output_path.parent)
    row_sum = cm.sum(axis=1, keepdims=True)
    normalized = cm / row_sum.clip(min=1)

    annotations = []
    for i in range(cm.shape[0]):
        row = []
        for j in range(cm.shape[1]):
            row.append(f"{normalized[i, j] * 100:.1f}%\n({cm[i, j]})")
        annotations.append(row)

    plt.figure(figsize=(10, 8), dpi=200)
    sns.heatmap(
        normalized,
        annot=annotations,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        vmin=0.0,
        vmax=1.0,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def export_classification_results(
    y_true: list[int],
    y_pred: list[int],
    sample_paths: list[str],
    class_names: list[str],
    output_dir: Path,
    extra_summary: dict | None = None,
) -> dict:
    ensure_dir(output_dir)

    report_text, report_dict = _format_report_text(y_true, y_pred, class_names)
    (output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(output_dir / "confusion_matrix_raw.csv", encoding="utf-8-sig")

    results_df = pd.DataFrame(
        {
            "path": sample_paths,
            "label_true": y_true,
            "label_pred": y_pred,
        }
    )
    results_df.to_csv(output_dir / "test_eval_results.csv", index=False, encoding="utf-8-sig")

    _save_confusion_matrix_plot(cm, class_names, output_dir / "confusion_matrix.png")

    summary = {
        "accuracy": report_dict["accuracy"],
        "macro_f1": report_dict["macro avg"]["f1-score"],
        "weighted_f1": report_dict["weighted avg"]["f1-score"],
        "support": int(sum(report_dict[name]["support"] for name in class_names)),
    }
    if extra_summary:
        summary.update(extra_summary)
    save_json(output_dir / "metrics_summary.json", summary)
    return summary
