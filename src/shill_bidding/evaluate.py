"""Metrics and figures for the held-out test set."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#0b0b0b"


def compute_metrics(y_true, y_pred, y_score) -> dict[str, float | int]:
    """Metrics for the fraud class, plus the number of each kind of error."""
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "average_precision": round(float(average_precision_score(y_true, y_score)), 4),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }


def plot_precision_recall(y_true, curves: dict[str, np.ndarray], rule: dict, path: Path) -> None:
    """Draw one curve per set of scores and mark the single-feature rule."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for (label, scores), color in zip(curves.items(), [BLUE, ORANGE], strict=True):
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        ax.step(
            recall,
            precision,
            where="post",
            color=color,
            linewidth=2,
            label=f"{label} (AP = {ap:.3f})",
        )
    ax.scatter(
        rule["recall"],
        rule["precision"],
        color=INK,
        s=60,
        zorder=3,
        clip_on=False,
        label="Rule: Successive_Outbidding > 0",
    )
    ax.axhline(
        np.mean(y_true), color="#898781", linewidth=1, linestyle="--", label="Share of fraud"
    )
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.03))
    ax.set_title("Precision and recall on held-out auctions", loc="left")
    ax.grid(color="#e1e0d9", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.13))
    _save(fig, path)


def plot_confusion_matrix(y_true, y_pred, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=["Normal", "Fraud"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(title, loc="left")
    _save(fig, path)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
