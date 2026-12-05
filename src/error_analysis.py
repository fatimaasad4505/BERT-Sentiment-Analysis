"""Phase 4B: error sampling, kept-text reconstruction, confidence/agreement tables and figures.

Works only on saved predictions (`results/test/test_predictions.parquet`). Loads at most a
tokenizer; never a model, never produces predictions.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bert_data import truncate_ids
from src.config import CLASS_COLORS, SEED
from src.evaluate import _color, _name, _save, _style

ERROR_TAGS = (
    "sarcasm_irony",
    "mixed_sentiment",
    "negation",
    "verdict_truncated",
    "plot_summary_dominates",
    "comparison_to_other_works",
    "label_noise",
    "other",
)
CONFIDENCE_EDGES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CUT_MARKER = " [...] "


def sample_errors(
    preds: pd.DataFrame, model: str = "bert", n_per_type: int = 20, seed: int = SEED
) -> pd.DataFrame:
    """Random sample of `model`'s false positives and false negatives.

    Each error type is sorted by `review_id` first, then `n_per_type` rows are drawn with
    `np.random.default_rng(seed)` without replacement (FP first, then FN, from one generator).
    Columns: review_id, error_type (FP/FN), label, pred, prob_pos, n_tokens.
    """
    pred_col, score_col = f"pred_{model}", f"score_{model}"
    rng = np.random.default_rng(seed)
    parts = []
    for etype, label, pred in (("FP", 0, 1), ("FN", 1, 0)):
        sub = preds[(preds["label"] == label) & (preds[pred_col] == pred)]
        sub = sub.sort_values("review_id").reset_index(drop=True)
        if n_per_type > len(sub):
            raise ValueError(f"only {len(sub)} {etype} rows, cannot draw {n_per_type}")
        idx = rng.choice(len(sub), size=n_per_type, replace=False)
        chosen = sub.iloc[idx]
        parts.append(
            pd.DataFrame(
                {
                    "review_id": chosen["review_id"].to_numpy(),
                    "error_type": etype,
                    "label": chosen["label"].to_numpy(),
                    "pred": chosen[pred_col].to_numpy(),
                    "prob_pos": chosen[score_col].to_numpy(),
                    "n_tokens": chosen["n_tokens"].to_numpy(),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def kept_text(text: str, tokenizer: Any, max_len: int, strategy: str) -> str:
    """The text the model actually saw: `truncate_ids` then `tokenizer.decode`.

    For `head_tail`, `" [...] "` marks where the middle was cut. Reviews that fit are returned
    unchanged. Only a tokenizer is needed. Decoding a lower-cased wordpiece tokenizer gives
    lower-cased text, which is what the model saw.
    """
    tok_logger = logging.getLogger("transformers.tokenization_utils_base")
    old = tok_logger.level
    tok_logger.setLevel(logging.ERROR)
    try:
        ids = list(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])
    finally:
        tok_logger.setLevel(old)
    if len(ids) <= max_len - 2:
        return text
    kept = truncate_ids(ids, max_len, strategy)
    if strategy == "head_tail":
        head_n = max_len // 4
        return tokenizer.decode(kept[:head_n]) + CUT_MARKER + tokenizer.decode(kept[head_n:])
    return tokenizer.decode(kept)


def confidence_table(
    label: Sequence[int] | np.ndarray,
    prob_pos: Sequence[float] | np.ndarray,
    edges: Sequence[float] = CONFIDENCE_EDGES,
) -> pd.DataFrame:
    """Accuracy by confidence = max(p, 1 - p); bins [lo, hi), the last one includes its upper edge.

    Columns: bin, lo, hi, n, accuracy (NaN if empty), n_errors, share_of_errors (of ALL errors).
    """
    y = np.asarray(label)
    p = np.asarray(prob_pos, dtype=float)
    conf = np.maximum(p, 1 - p)
    wrong = ((p >= 0.5).astype(int) != y)
    total_err = int(wrong.sum())
    rows = []
    last = len(edges) - 2
    for i, (lo, hi) in enumerate(itertools.pairwise(edges)):
        m = (conf >= lo) & ((conf <= hi) if i == last else (conf < hi))
        n = int(m.sum())
        ne = int(wrong[m].sum())
        rows.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == last else ')'}",
                "lo": lo,
                "hi": hi,
                "n": n,
                "accuracy": float(1 - ne / n) if n else float("nan"),
                "n_errors": ne,
                "share_of_errors": float(ne / total_err) if total_err else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def agreement_table(preds: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Counts and shares of both right / only a right / only b right / both wrong."""
    y = preds["label"].to_numpy()
    a_ok = preds[f"pred_{a}"].to_numpy() == y
    b_ok = preds[f"pred_{b}"].to_numpy() == y
    n = len(y)
    cats = [
        ("both right", a_ok & b_ok),
        (f"only {a} right", a_ok & ~b_ok),
        (f"only {b} right", ~a_ok & b_ok),
        ("both wrong", ~a_ok & ~b_ok),
    ]
    return pd.DataFrame(
        [{"category": c, "n": int(m.sum()), "share": float(m.mean()) if n else float("nan")}
         for c, m in cats]
    )


# ------------------------------------------------------------------------------- figures
def plot_val_vs_test(metrics: pd.DataFrame, path: Path) -> Path:
    """Validation F1 vs test F1 per model, paired points joined by a line. `metrics` has
    columns model, val_f1, f1 (test)."""
    _style()
    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = np.arange(len(metrics))
    for xi, (_, r) in zip(x, metrics.iterrows()):
        ax.plot([xi, xi], [r["val_f1"], r["f1"]], color=_color(r["model"]), lw=2, alpha=0.6)
        d = r["f1"] - r["val_f1"]
        ax.text(xi + 0.08, (r["val_f1"] + r["f1"]) / 2, f"{d:+.4f}", va="center", fontsize=9)
    ax.scatter(x, metrics["val_f1"], marker="o", s=70, facecolor="white",
               edgecolor=[_color(m) for m in metrics["model"]], linewidth=2, zorder=3,
               label="Validation F1 (2,491 reviews)")
    ax.scatter(x, metrics["f1"], marker="s", s=70, color=[_color(m) for m in metrics["model"]],
               zorder=3, label="Test F1 (25,000 reviews)")
    ax.set_xticks(x, [_name(m).replace("TF-IDF + ", "TF-IDF +\n") for m in metrics["model"]])
    ax.set_xlabel("Model")
    ax.set_ylabel("F1 (positive = 1)")
    ax.set_title("Validation F1 vs test F1 per model (label = test − validation)")
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_f1_vs_cpu_speed(eff: pd.DataFrame, f1: Mapping[str, float], path: Path) -> Path:
    """x = CPU ms per 1k reviews (log), y = test F1, one labelled point per model.
    `eff` has columns model, cpu_ms_per_1k."""
    _style()
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for _, r in eff.iterrows():
        k = r["model"]
        ax.scatter(r["cpu_ms_per_1k"], f1[k], s=130, color=_color(k), edgecolor="black",
                   zorder=3, label=_name(k))
    offsets = {"nb": (10, -16), "lr": (14, -34), "svm": (10, 20), "distilbert": (-12, -24),
               "bert": (-12, -24)}
    for _, r in eff.iterrows():
        k = r["model"]
        ax.annotate(f"{_name(k)}\nF1 {f1[k]:.4f}", (r["cpu_ms_per_1k"], f1[k]),
                    textcoords="offset points", xytext=offsets.get(k, (8, 6)), fontsize=8,
                    ha="left" if offsets.get(k, (8, 0))[0] > 0 else "right")
    ax.set_xscale("log")
    ax.set_xlim(eff["cpu_ms_per_1k"].min() * 0.6, eff["cpu_ms_per_1k"].max() * 3)
    ax.set_xlabel("CPU time per 1,000 reviews, ms (log scale; includes preprocessing)")
    ax.set_ylabel("Test F1")
    ax.set_title("Test F1 vs CPU inference cost")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, path)


def plot_confidence_hist(
    label: Sequence[int] | np.ndarray, prob_pos: Sequence[float] | np.ndarray, path: Path,
    model: str = "bert",
) -> Path:
    """Histogram of `prob_pos`, correct vs wrong predictions stacked (log y so errors are visible)."""
    _style()
    y = np.asarray(label)
    p = np.asarray(prob_pos, dtype=float)
    wrong = (p >= 0.5).astype(int) != y
    bins = np.linspace(0, 1, 21)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.hist([p[~wrong], p[wrong]], bins=bins, stacked=True,
            color=[CLASS_COLORS[1], CLASS_COLORS[0]],
            label=[f"Correct (n = {int((~wrong).sum()):,})", f"Wrong (n = {int(wrong.sum()):,})"])
    ax.axvline(0.5, color="black", ls="--", lw=1, label="Decision threshold 0.5")
    ax.set_yscale("log")
    ax.set_xlabel("Predicted probability of positive (prob_pos)")
    ax.set_ylabel("Number of test reviews (log scale)")
    ax.set_title(f"{_name(model)}: confidence of correct vs wrong predictions")
    ax.legend(loc="upper center")
    return _save(fig, path)


def plot_error_categories(tags: pd.DataFrame, path: Path, model: str = "bert") -> Path:
    """Horizontal bars of primary-tag counts split FP/FN. `tags` has primary_tag, error_type."""
    _style()
    ct = pd.crosstab(tags["primary_tag"], tags["error_type"])
    for c in ("FP", "FN"):
        if c not in ct:
            ct[c] = 0
    ct = ct.loc[ct.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    y = np.arange(len(ct))
    ax.barh(y, ct["FP"], color=CLASS_COLORS[0], label="False positive (true neg, predicted pos)")
    ax.barh(y, ct["FN"], left=ct["FP"], color=CLASS_COLORS[1],
            label="False negative (true pos, predicted neg)")
    for yi, (_, r) in zip(y, ct.iterrows()):
        ax.text(r["FP"] + r["FN"] + 0.15, yi, f"{int(r['FP'] + r['FN'])}", va="center", fontsize=9)
    ax.set_yticks(y, [t.replace("_", " ") for t in ct.index])
    ax.set_xlabel(f"Number of tagged errors (sample of {len(tags)} {_name(model)} errors)")
    ax.set_ylabel("Primary error tag")
    ax.set_title(f"{_name(model)}: primary tags of {len(tags)} randomly sampled test errors")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, path)

