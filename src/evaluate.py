"""Evaluation helpers shared across phases (grows in Phase 4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import LENGTH_BUCKETS, MODEL_COLORS, MODEL_DISPLAY_NAMES

FIG_DPI = 150


def classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Binary metrics (positive label 1). `confusion_matrix` is [[TN, FP], [FN, TP]]."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": None if y_score is None else round(float(roc_auc_score(y_true, y_score)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "n": len(y_true),
    }


def positive_scores(model: Any, X: Any) -> np.ndarray:
    """Score for the positive class: predict_proba[:, 1] if available, else decision_function."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1])
    return np.asarray(model.decision_function(X))


# =========================================================================== Phase 2B helpers
# Generic (model-agnostic) plotting / testing helpers; Phase 4 reuses them with BERT.
BUCKET_EDGES: tuple[int, ...] = tuple(b[1] for b in LENGTH_BUCKETS[:-1])  # (128, 256, 512)
METRIC_LABELS: dict[str, str] = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1", "roc_auc": "ROC-AUC",
}  # fmt: skip


def _style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.dpi"] = FIG_DPI
    plt.rcParams["savefig.dpi"] = FIG_DPI


def _save(fig: plt.Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _color(key: str) -> str:
    return MODEL_COLORS.get(key, "#7f7f7f")


def _name(key: str) -> str:
    return MODEL_DISPLAY_NAMES.get(key, key)


def plot_metric_comparison(
    metrics: Mapping[str, Mapping[str, float]],
    path: Path,
    metric_names: Sequence[str] = ("accuracy", "precision", "recall", "f1", "roc_auc"),
    y_min: float = 0.80,
    title: str = "Validation metrics by model",
) -> Path:
    """Grouped bars: metrics on x, hue = model. `metrics` = {model_key: {metric: value}}."""
    _style()
    keys = list(metrics)
    width = 0.8 / len(keys)
    x = np.arange(len(metric_names))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, k in enumerate(keys):
        vals = [metrics[k][m] for m in metric_names]
        bars = ax.bar(x + (i - (len(keys) - 1) / 2) * width, vals, width, label=_name(k),
                      color=_color(k), edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=8, rotation=90)
    ax.set_xticks(x, [METRIC_LABELS.get(m, m) for m in metric_names])
    ax.set_ylim(y_min, 1.0)
    ax.set_xlabel("Metric")
    ax.set_ylabel(f"Score (axis starts at {y_min:.2f})")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=len(keys), frameon=False)
    return _save(fig, path)


def plot_confusion_matrices(
    cms: Mapping[str, Sequence[Sequence[int]]], path: Path,
    title: str = "Validation confusion matrices (counts and row %)",
) -> Path:
    """One panel per model; `cms` = {model_key: [[TN, FP], [FN, TP]]}. Annotates count + row %."""
    _style()
    keys = list(cms)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 4.6), squeeze=False)
    labels = ["negative", "positive"]
    for ax, k in zip(axes[0], keys):
        cm = np.asarray(cms[k], dtype=float)
        pct = cm / cm.sum(axis=1, keepdims=True) * 100
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(cm[i, j]):,}\n{pct[i, j]:.1f}%", ha="center", va="center",
                        fontsize=12, color="white" if pct[i, j] > 55 else "black")
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(_name(k), color=_color(k), fontsize=11)
        ax.grid(False)
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return _save(fig, path)


def plot_roc_curves(
    y_true: Sequence[int] | np.ndarray,
    scores: Mapping[str, Sequence[float] | np.ndarray],
    path: Path,
    title: str = "Validation ROC curves",
) -> Path:
    """All models on one axes; AUC in the legend. `scores` = {model_key: positive-class score}."""
    _style()
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for i, (k, s) in enumerate(scores.items()):
        fpr, tpr, _ = roc_curve(y_true, s)
        # distinct line styles so near-identical curves (e.g. LR vs SVM) stay visible
        ax.plot(fpr, tpr, color=_color(k), lw=2, ls=("-", "--", ":")[i % 3],
                label=f"{_name(k)} (AUC = {roc_auc_score(y_true, s):.4f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return _save(fig, path)


def bucket_labels(edges: Sequence[int] = BUCKET_EDGES) -> list[str]:
    """['≤128', '129–256', '257–512', '>512'] for edges (128, 256, 512)."""
    labels = [f"≤{edges[0]}"]
    labels += [f"{lo + 1}–{hi}" for lo, hi in itertools.pairwise(edges)]
    labels.append(f">{edges[-1]}")
    return labels


def accuracy_by_bucket(
    y_true: Sequence[int] | np.ndarray,
    preds: Mapping[str, Sequence[int] | np.ndarray],
    lengths: Sequence[int] | np.ndarray,
    edges: Sequence[int] = BUCKET_EDGES,
) -> pd.DataFrame:
    """Long table (bucket, model, n, accuracy). Bucket upper edges are inclusive (≤128 etc.).

    An empty bucket gives n = 0 and accuracy NaN.
    """
    y = np.asarray(y_true)
    ln = np.asarray(lengths)
    if len(y) != len(ln):
        raise ValueError("y_true and lengths must have the same length")
    labels = bucket_labels(edges)
    idx = np.searchsorted(np.asarray(edges), ln, side="left")  # ln <= edge[0] -> 0
    rows = []
    for k, p in preds.items():
        p = np.asarray(p)
        if len(p) != len(y):
            raise ValueError(f"predictions for {k!r} have the wrong length")
        for b, lab in enumerate(labels):
            m = idx == b
            n = int(m.sum())
            rows.append({"bucket": lab, "model": k, "n": n,
                         "accuracy": float((p[m] == y[m]).mean()) if n else float("nan")})
    return pd.DataFrame(rows)


def plot_accuracy_by_bucket(
    table: pd.DataFrame, path: Path, title: str = "Validation accuracy by review length"
) -> Path:
    """Grouped bars per length bucket, hue = model; n per bucket in the x tick labels."""
    _style()
    buckets = list(dict.fromkeys(table["bucket"]))
    keys = list(dict.fromkeys(table["model"]))
    width = 0.8 / len(keys)
    x = np.arange(len(buckets))
    lo = float(np.floor((table["accuracy"].min() - 0.03) * 20) / 20)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, k in enumerate(keys):
        sub = table[table["model"] == k].set_index("bucket").loc[buckets]
        bars = ax.bar(x + (i - (len(keys) - 1) / 2) * width, sub["accuracy"], width,
                      label=_name(k), color=_color(k), edgecolor="white")
        for b, v in zip(bars, sub["accuracy"]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=8, rotation=90)
    ns = table.drop_duplicates("bucket").set_index("bucket")["n"]
    ax.set_xticks(x, [f"{b}\n(n = {int(ns[b]):,})" for b in buckets])
    ax.set_ylim(lo, min(1.0, float(table["accuracy"].max()) + 0.04))
    ax.set_xlabel("Review length in BERT tokens (bert-base-uncased, incl. special tokens)")
    ax.set_ylabel(f"Accuracy (axis starts at {lo:.2f})")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(keys), frameon=False)
    return _save(fig, path)


def most_confident_errors(
    df: pd.DataFrame, n: int = 5, label_col: str = "label", pred_col: str = "pred",
    score_col: str = "score",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(false positives, false negatives): the n errors furthest from the decision boundary.

    Scores are positive-class scores (higher = more positive), so the most confident false positive
    has the highest score and the most confident false negative the lowest.
    """
    fp = df[(df[label_col] == 0) & (df[pred_col] == 1)].nlargest(n, score_col)
    fn = df[(df[label_col] == 1) & (df[pred_col] == 0)].nsmallest(n, score_col)
    return fp, fn


def mcnemar_exact(
    y_true: Sequence[int] | np.ndarray,
    pred_a: Sequence[int] | np.ndarray,
    pred_b: Sequence[int] | np.ndarray,
) -> dict[str, float | int]:
    """Exact (binomial) two-sided McNemar test on paired predictions.

    b = A correct & B wrong, c = A wrong & B correct. p = binomtest(min(b, c), b + c, 0.5);
    with no discordant pairs p = 1.0.
    """
    y, a, bb = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    a_ok, b_ok = a == y, bb == y
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    n = b + c
    p = 1.0 if n == 0 else float(stats.binomtest(min(b, c), n, 0.5).pvalue)
    return {"b": b, "c": c, "n_discordant": n, "p_value": p}


def agreement_stats(
    y_true: Sequence[int] | np.ndarray, preds: Mapping[str, Sequence[int] | np.ndarray]
) -> dict[str, float | int]:
    """How often all models give the same label, and accuracy on agreed vs disagreed reviews.

    On disagreed reviews 'mean_model_accuracy' is the average of the individual accuracies.
    """
    y = np.asarray(y_true)
    P = np.vstack([np.asarray(p) for p in preds.values()])
    agree = (P == P[0]).all(axis=0)
    out: dict[str, float | int] = {
        "n": len(y), "n_agree": int(agree.sum()), "n_disagree": int((~agree).sum()),
        "pct_agree": float(100 * agree.mean()),
        "acc_agreed": float((P[0][agree] == y[agree]).mean()) if agree.any() else float("nan"),
    }
    out["acc_disagreed_mean_model"] = (
        float((P[:, ~agree] == y[~agree]).mean()) if (~agree).any() else float("nan")
    )
    return out
