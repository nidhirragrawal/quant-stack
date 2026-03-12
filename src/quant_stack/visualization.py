from __future__ import annotations

import os
from pathlib import Path

_matplotlib_config_dir = Path(".matplotlib-cache")
_matplotlib_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_config_dir.resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve


def _safe_name(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")


def save_classification_plots(
    output_dir: str,
    split_name: str,
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None,
    timestamps: np.ndarray | list[object] | None,
) -> list[str]:
    model_dir = Path(output_dir) / split_name / _safe_name(model_name)
    model_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = [
        _save_confusion_matrix(model_dir, y_true, y_pred),
        _save_prediction_timeline(model_dir, y_true, y_pred, y_score, timestamps),
    ]
    if y_score is not None and len(np.unique(y_true)) > 1:
        saved_paths.append(_save_roc_curve(model_dir, y_true, y_score))
    return [str(path) for path in saved_paths]


def save_classification_summary_plot(
    output_dir: str,
    split_name: str,
    results: list[dict[str, object]],
) -> str | None:
    rows = [row for row in results if row.get("metrics")]
    if not rows:
        return None

    model_names = [row["model"] for row in rows]
    accuracy = [row["metrics"].get("accuracy", 0.0) for row in rows]
    f1 = [row["metrics"].get("f1", 0.0) for row in rows]
    roc_auc = [row["metrics"].get("roc_auc", 0.0) for row in rows]

    x = np.arange(len(model_names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, accuracy, width=width, label="Accuracy", color="#3b82f6")
    ax.bar(x, f1, width=width, label="F1", color="#10b981")
    ax.bar(x + width, roc_auc, width=width, label="ROC AUC", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title(f"Classification Metrics: {split_name}")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = Path(output_dir) / split_name / "classification_summary.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return str(path)


def _save_confusion_matrix(model_dir: Path, y_true: np.ndarray, y_pred: np.ndarray) -> Path:
    fig, ax = plt.subplots(figsize=(5, 4))
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["Down", "Up"])
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    path = model_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _save_roc_curve(model_dir: Path, y_true: np.ndarray, y_score: np.ndarray) -> Path:
    fig, ax = plt.subplots(figsize=(5, 4))
    fpr, tpr, _ = roc_curve(y_true, y_score)
    ax.plot(fpr, tpr, color="#ef4444", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    fig.tight_layout()
    path = model_dir / "roc_curve.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _save_prediction_timeline(
    model_dir: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None,
    timestamps: np.ndarray | list[object] | None,
) -> Path:
    x = np.arange(len(y_true))
    if timestamps is not None and len(timestamps) == len(y_true):
        x_labels = np.asarray(timestamps)
        x = np.arange(len(x_labels))
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.step(x, y_true, where="mid", label="Actual Direction", color="#111827", linewidth=2)
    ax.step(x, y_pred, where="mid", label="Predicted Direction", color="#2563eb", linewidth=1.8, alpha=0.9)
    if y_score is not None:
        ax.plot(x, y_score, label="Predicted Up Probability", color="#f97316", linewidth=1.4, alpha=0.85)
    ax.set_ylim(-0.1, 1.1)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Down", "Up"])
    ax.set_title("Up/Down Prediction Timeline")
    ax.set_xlabel("Test Observations")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")
    fig.tight_layout()
    path = model_dir / "prediction_timeline.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path
