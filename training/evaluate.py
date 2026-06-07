"""Metrics + plotting for the held-out test set.

Sensitivity (recall of the malignant class) and specificity matter more than raw
accuracy for a screening task, so we compute and surface all of them.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs without a display
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

import config


@torch.no_grad()
def predict_probs(model, loader, device: str):
    """Return (probabilities_of_malignant, true_labels) over a data loader."""
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        logits = model(x.to(device))
        p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        probs.append(p)
        labels.append(np.asarray(y))
    return np.concatenate(probs), np.concatenate(labels)


def select_threshold_youden(y_true, y_prob) -> float:
    """Pick the malignant-probability cutoff that maximises Youden's J
    (sensitivity + specificity - 1) on the given (validation) data. For a
    screening task this favours catching cancers over the arbitrary 0.5 cutoff."""
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    best = thresholds[int(np.argmax(j))]
    # roc_curve can return inf as the first threshold; clamp to a usable range.
    return float(min(max(best, 0.0), 1.0))


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Accuracy, sensitivity, specificity, AUC + raw confusion-matrix counts."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total = int(cm.sum())

    accuracy = (tp + tn) / total if total else float("nan")
    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = float("nan")  # only one class present

    return {
        "accuracy": float(accuracy),
        "sensitivity_recall": float(sensitivity),
        "specificity": float(specificity),
        "roc_auc": auc,
        "threshold": threshold,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "support": {"negative": int(tn + fp), "positive": int(tp + fn)},
    }


def plot_roc(y_true, y_prob, out_path: Path) -> None:
    y_true = np.asarray(y_true).astype(int)
    fig, ax = plt.subplots(figsize=(5, 5))
    if len(np.unique(y_true)) < 2:
        ax.text(0.5, 0.5, "ROC unavailable\n(only one class in test set)",
                ha="center", va="center")
    else:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"ROC (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Chance")
        ax.legend(loc="lower right")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curve — Malignant vs Benign/Normal")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, y_prob, out_path: Path, threshold: float = 0.5,
                   y_pred=None, title: str = "Confusion Matrix (held-out test set)") -> None:
    y_true = np.asarray(y_true).astype(int)
    if y_pred is None:
        y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    else:
        y_pred = np.asarray(y_pred).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1], labels=config.CLASS_NAMES)
    ax.set_yticks([0, 1], labels=config.CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title)
    thresh = cm.max() / 2 if cm.max() else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
