"""Phase 3B: load finished BERT run artefacts and plot the analysis figures.

Reads only validation artefacts (`results/bert/runs/<run_id>/`). Never touches the test split.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.config import BERT_RUNS_DIR, MODEL_COLORS
from src.evaluate import _save, _style

STRATEGY_COLORS = {"head": "#1f77b4", "head_tail": "#2ca02c"}
STRATEGY_LABELS = {"head": "head (first 254)", "head_tail": "head + tail (64 + 190)"}
RESULT_COLUMNS = [
    "run_id", "model", "strategy", "n_train", "val_accuracy", "val_precision", "val_recall",
    "val_f1", "val_roc_auc", "best_epoch", "train_time_s", "val_inference_ms_per_1k_gpu",
    "peak_vram_gb", "model_size_mb",
]  # fmt: skip


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _scalars(d: Mapping[str, Any]) -> dict[str, Any]:
    """Top-level entries that are plain scalars (drops nested dicts and lists)."""
    return {k: v for k, v in d.items() if not isinstance(v, (dict, list))}


def load_runs(runs_dir: Path = BERT_RUNS_DIR) -> pd.DataFrame:
    """One row per finished run (those with `metrics_val.json`), sorted by run_id.

    Columns: scalar fields of `config.json` plus scalars of `metrics_val.json`; on a name clash
    (`n_train`) the metrics value wins, so full-train runs report their real size, not null.
    """
    rows = []
    for d in sorted(p for p in Path(runs_dir).iterdir() if p.is_dir()):
        metrics_path, config_path = d / "metrics_val.json", d / "config.json"
        if not (metrics_path.exists() and config_path.exists()):
            continue  # unfinished run: metrics_val.json is the completion marker
        row = _scalars(_read_json(config_path))
        row.update(_scalars(_read_json(metrics_path)))
        row["run_id"] = d.name
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def load_curves(run_id: str, runs_dir: Path = BERT_RUNS_DIR) -> pd.DataFrame:
    """Training/validation curves from `log_history.json`.

    Columns: step, epoch (fractional), train_loss, val_loss, val_f1. Train loss is logged every
    N steps and validation every quarter epoch, so each row has NaN where it was not logged.
    """
    history = _read_json(Path(runs_dir) / run_id / "log_history.json")
    rows: dict[int, dict[str, Any]] = {}
    for h in history:
        if "step" not in h or "epoch" not in h:
            continue
        r = rows.setdefault(int(h["step"]), {"step": int(h["step"]), "epoch": float(h["epoch"])})
        if "loss" in h:
            r["train_loss"] = h["loss"]
        if "eval_loss" in h:
            r["val_loss"] = h["eval_loss"]
            r["val_f1"] = h.get("eval_f1", np.nan)
    df = pd.DataFrame(list(rows.values())).sort_values("step").reset_index(drop=True)
    for c in ("train_loss", "val_loss", "val_f1"):
        if c not in df:
            df[c] = np.nan
    return df[["step", "epoch", "train_loss", "val_loss", "val_f1"]]


def build_results_table(runs: pd.DataFrame) -> pd.DataFrame:
    """The `bert_results.csv` table: one row per run, fixed column order."""
    out = runs.rename(columns={
        "model_key": "model", "accuracy": "val_accuracy", "precision": "val_precision",
        "recall": "val_recall", "f1": "val_f1", "roc_auc": "val_roc_auc",
    })  # fmt: skip
    return out[RESULT_COLUMNS].reset_index(drop=True)


def load_predictions(
    run_id: str, val: pd.DataFrame, runs_dir: Path = BERT_RUNS_DIR
) -> pd.DataFrame:
    """Run predictions joined to the validation split on `review_id` (never on position).

    Asserts that every validation id is present exactly once and that labels agree. Returns the
    rows in validation order with `text_clean` added.
    """
    p = pd.read_parquet(Path(runs_dir) / run_id / "val_predictions.parquet")
    if p["review_id"].duplicated().any() or set(p["review_id"]) != set(val["review_id"]):
        raise AssertionError(f"{run_id}: review_ids do not match the validation split")
    m = val[["review_id", "text_clean"]].merge(
        p, on="review_id", how="left", validate="one_to_one"
    )
    if not (m["label"].to_numpy() == val["label"].to_numpy()).all():
        raise AssertionError(f"{run_id}: labels disagree with the validation split")
    return m


def verify_run(run_id: str, val: pd.DataFrame, runs_dir: Path = BERT_RUNS_DIR) -> dict[str, float]:
    """Recompute accuracy / F1 from the prediction parquet and compare to `metrics_val.json`."""
    m = load_predictions(run_id, val, runs_dir)
    metrics = _read_json(Path(runs_dir) / run_id / "metrics_val.json")
    acc = round(float(accuracy_score(m["label"], m["pred"])), 4)
    f1 = round(float(f1_score(m["label"], m["pred"], pos_label=1)), 4)
    if acc != metrics["accuracy"] or f1 != metrics["f1"]:
        raise AssertionError(f"{run_id}: parquet gives acc {acc}, F1 {f1}; metrics say {metrics}")
    return {"accuracy": acc, "f1": f1}


# =============================================================================== figures
def plot_training_curves(
    curves: pd.DataFrame, best_epoch: float, path: Path, color: str = MODEL_COLORS["bert"],
    title: str = "Final BERT (head + tail): training curves",
) -> Path:
    """(a) train and validation loss, (b) validation F1 with the best checkpoint marked."""
    _style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    tr = curves.dropna(subset=["train_loss"])
    va = curves.dropna(subset=["val_loss"])
    a.plot(tr["epoch"], tr["train_loss"], color=color, lw=1.6, label="Train loss (logged every 50 steps)")
    a.plot(va["epoch"], va["val_loss"], color="#444444", lw=1.8, marker="o", label="Validation loss")
    a.set_xlabel("Epoch")
    a.set_ylabel("Cross-entropy loss")
    a.set_title("(a) Loss")
    a.legend()
    b.plot(va["epoch"], va["val_f1"], color=color, lw=1.8, marker="o", label="Validation F1")
    best = va.iloc[(va["epoch"] - best_epoch).abs().argmin()]
    b.scatter([best["epoch"]], [best["val_f1"]], s=170, facecolors="none", edgecolors="black",
              linewidths=2, zorder=5, label=f"Best checkpoint (epoch {best['epoch']:.2f})")
    b.annotate(f"{best['val_f1']:.4f}", (best["epoch"], best["val_f1"]), textcoords="offset points",
               xytext=(-10, -22), ha="right")
    b.set_xlabel("Epoch")
    b.set_ylabel("Validation F1")
    b.set_title("(b) Validation F1")
    b.legend(loc="lower right")
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return _save(fig, path)


def plot_strategy_by_bucket(
    table: pd.DataFrame, path: Path, title: str = "Validation accuracy by review length: head vs head + tail"
) -> Path:
    """Grouped bars per length bucket for the two truncation strategies (n in the tick labels).

    `table` is the long table from `evaluate.accuracy_by_bucket` with model keys head / head_tail.
    """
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
                      label=STRATEGY_LABELS.get(k, k), color=STRATEGY_COLORS.get(k, "#7f7f7f"),
                      edgecolor="white")
        for bar, v in zip(bars, sub["accuracy"]):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=9)
    ns = table.drop_duplicates("bucket").set_index("bucket")["n"]
    ax.set_xticks(x, [f"{b}\n(n = {int(ns[b]):,})" for b in buckets])
    ax.set_ylim(lo, min(1.0, float(table["accuracy"].max()) + 0.04))
    ax.set_xlabel("Review length in BERT tokens (incl. special tokens; max_len = 256)")
    ax.set_ylabel(f"Accuracy (axis starts at {lo:.2f})")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(keys), frameon=False)
    return _save(fig, path)


def plot_bert_vs_distilbert(
    rows: Mapping[str, Mapping[str, float]], path: Path,
    title: str = "BERT-base vs DistilBERT (same data, same truncation)",
) -> Path:
    """Three panels: validation F1, training time, GPU inference time. `rows` = {key: {...}}."""
    _style()
    panels = [
        ("val_f1", "Validation F1", "(a) Validation F1", "{:.4f}"),
        ("train_time_s", "Training time (s)", "(b) Training time", "{:.0f}"),
        ("val_inference_ms_per_1k_gpu", "GPU inference (ms per 1,000 reviews)",
         "(c) Inference time", "{:.0f}"),
    ]  # fmt: skip
    keys = list(rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (col, ylabel, ttl, fmt) in zip(axes, panels):
        vals = [rows[k][col] for k in keys]
        bars = ax.bar(keys, vals, color=[MODEL_COLORS.get(k, "#7f7f7f") for k in keys],
                      edgecolor="white")
        ax.set_xticks(range(len(keys)), [rows[k].get("label", k) for k in keys])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, fmt.format(v), ha="center", va="bottom")
        if col == "val_f1":
            ax.set_ylim(min(vals) - 0.02, max(vals) + 0.01)
            ylabel += f" (axis starts at {min(vals) - 0.02:.2f})"
        else:
            ax.set_ylim(0, max(vals) * 1.15)
        ax.set_xlabel("Model")
        ax.set_ylabel(ylabel)
        ax.set_title(ttl)
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return _save(fig, path)


def plot_learning_curve(
    points: Sequence[tuple[int, float]], svm_f1: float, path: Path,
    title: str = "BERT learning curve: validation F1 vs training-set size",
) -> Path:
    """Validation F1 against n_train (log x), labelled points and a dashed SVM reference line."""
    _style()
    pts = sorted(points)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, ys, color=MODEL_COLORS["bert"], marker="o", lw=2, label="BERT-base (head + tail)")
    for xv, yv in pts:
        ax.annotate(f"{yv:.4f}\n(n = {xv:,})", (xv, yv), textcoords="offset points",
                    xytext=(0, -38), ha="center", fontsize=9)
    ax.axhline(svm_f1, ls="--", color=MODEL_COLORS["svm"], lw=2,
               label=f"TF-IDF + SVM (full train set): {svm_f1:.4f}")
    ax.set_xscale("log")
    ax.set_xticks(xs, [f"{v:,}" for v in xs])
    ax.minorticks_off()
    ax.set_xlim(xs[0] * 0.6, xs[-1] * 1.7)
    ax.set_ylim(min(min(ys), svm_f1) - 0.04, max(max(ys), svm_f1) + 0.02)
    ax.set_xlabel("Training reviews (log scale)")
    ax.set_ylabel("Validation F1")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return _save(fig, path)
