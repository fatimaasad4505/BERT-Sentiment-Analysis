"""Phase 4A: the one-time held-out test evaluation of the five frozen models.

This is the ONLY module that may load the test split (`load_splits(("train", "val", "test"))`) or
produce predictions on it. `run_test_evaluation` writes `TEST_DONE_MARKER` as its very last action
and refuses to run again while that file exists (unless `force=True` / `--force`).

Decision rule (fixed in advance): transformers predict positive when prob_pos >= 0.5; baselines use
their own `predict`. Nothing is chosen or changed after test results are seen.

Usage:
    .venv/Scripts/python.exe -m src.test_eval --check-val   # validation reproduction gate only
    .venv/Scripts/python.exe -m src.test_eval [--force]     # the one test run
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    BASELINES_RESULTS_DIR,
    BERT_RUNS_DIR,
    CPU_TIMING_N,
    INFER_BATCH_CPU,
    INFER_BATCH_GPU,
    LOGS_DIR,
    MODEL_DISPLAY_NAMES,
    N_BOOTSTRAP,
    PHASE4_MODELS,
    ROOT,
    SEED,
    TEST_DONE_MARKER,
    TEST_RESULTS_DIR,
    ensure_dirs,
)
from src.data import dedupe_key, load_splits, make_debug_subset
from src.evaluate import classification_metrics, mcnemar_exact
from src.inference import (
    TRANSFORMER_SELECTION_KEYS,
    load_baseline,
    load_transformer,
    model_fingerprints,
    predict_baseline,
    predict_transformer,
    resolve_run,
)

log = logging.getLogger("phase4")
LOG_PATH = LOGS_DIR / "phase4_test_eval.log"
DECISION_RULE = (
    "transformers: positive iff prob_pos >= 0.5 (argmax of the softmax); "
    "baselines: their own predict(); no threshold tuning"
)
TRANSFORMERS = tuple(k for k in PHASE4_MODELS if k in TRANSFORMER_SELECTION_KEYS)
BASELINES = tuple(k for k in PHASE4_MODELS if k not in TRANSFORMER_SELECTION_KEYS)

# Validation-reproduction tolerances (fixed by the Phase 4 protocol; never loosened).
GATE_MIN_AGREEMENT = 0.995
GATE_MAX_DELTA = 0.002


# =========================================================================== pure helpers
@functools.lru_cache(maxsize=2)
def _boot_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    """One (n_boot, n) resampling matrix, identical for every model/metric (=> paired intervals)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n), dtype=np.int32)


def _boot_metric(y_true: np.ndarray, y_pred: np.ndarray, metric: str, idx: np.ndarray) -> np.ndarray:
    """Metric value for each bootstrap resample (rows of `idx`)."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    if metric == "accuracy":
        return (y == p)[idx].mean(axis=1)
    if metric == "f1":
        tp = ((y == 1) & (p == 1))[idx].sum(axis=1)
        fp = ((y == 0) & (p == 1))[idx].sum(axis=1)
        fn = ((y == 1) & (p == 0))[idx].sum(axis=1)
        denom = 2 * tp + fp + fn
        return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    raise ValueError(f"metric must be 'accuracy' or 'f1', got {metric!r}")


def bootstrap_ci(
    y_true: Any, y_pred: Any, metric: str, n_boot: int = N_BOOTSTRAP, seed: int = SEED
) -> tuple[float, float]:
    """Percentile 95% bootstrap interval of accuracy or F1 (positive label 1)."""
    y = np.asarray(y_true)
    idx = _boot_indices(len(y), n_boot, seed)
    vals = _boot_metric(y, np.asarray(y_pred), metric, idx)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_diff(
    y_true: Any, pred_a: Any, pred_b: Any, metric: str, n_boot: int = N_BOOTSTRAP, seed: int = SEED
) -> dict[str, float]:
    """Metric(a) - metric(b) over the same resamples: point, bootstrap mean, 95% interval, share<=0."""
    y = np.asarray(y_true)
    idx = _boot_indices(len(y), n_boot, seed)
    a = _boot_metric(y, np.asarray(pred_a), metric, idx)
    b = _boot_metric(y, np.asarray(pred_b), metric, idx)
    d = a - b
    lo, hi = np.percentile(d, [2.5, 97.5])
    pa = _boot_metric(y, np.asarray(pred_a), metric, np.arange(len(y))[None, :])[0]
    pb = _boot_metric(y, np.asarray(pred_b), metric, np.arange(len(y))[None, :])[0]
    return {
        "point_diff": float(pa - pb),
        "mean_diff": float(d.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "share_le_0": float((d <= 0).mean()),
        "n_boot": int(n_boot),
    }


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (capped at 1, monotone in the sorted order)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        out[name] = running
    return {k: out[k] for k in pvalues}


def train_overlap_mask(
    test_df: pd.DataFrame, train_df: pd.DataFrame, val_df: pd.DataFrame
) -> np.ndarray:
    """True for test rows whose Phase 1 duplicate key (`dedupe_key(text)`: light-cleaned, lowercased
    raw text) also occurs in train or val (together = the deduplicated train set that Phase 1
    compared against when it counted the 123 train-test overlap rows)."""
    keys = set(train_df["text"].map(dedupe_key)) | set(val_df["text"].map(dedupe_key))
    return test_df["text"].map(dedupe_key).isin(keys).to_numpy()


def n_learned_weights(model: Any) -> int:
    """LR/SVM: coef_ + intercept_; NB: feature_log_prob_ + class_log_prior_; transformers: params."""
    if hasattr(model, "steps"):  # sklearn Pipeline -> final estimator
        model = model[-1]
    if hasattr(model, "num_parameters"):
        return int(model.num_parameters())
    if hasattr(model, "coef_"):
        return int(model.coef_.size + model.intercept_.size)
    if hasattr(model, "feature_log_prob_"):
        return int(model.feature_log_prob_.size + model.class_log_prior_.size)
    raise TypeError(f"Don't know how to count learned weights of {type(model).__name__}")


# =========================================================================== small utilities
def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _setup_logging() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for h in (logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def _cpu_name() -> str:
    from src.baselines import cpu_name

    return cpu_name()


def _git_commit() -> str:
    from src.baselines import _git_commit as g

    return g()


def _versions() -> dict[str, str]:
    import sklearn
    import torch
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "python": platform.python_version(),
    }


def _free_cuda() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _val_reference() -> dict[str, dict[str, float]]:
    """Stored validation accuracy/F1 of each model (Phase 2 csv / Phase 3 metrics_val.json)."""
    ref: dict[str, dict[str, float]] = {}
    table = pd.read_csv(BASELINES_RESULTS_DIR / "baseline_results.csv", encoding="utf-8")
    for _, r in table.iterrows():
        ref[str(r["model"])] = {"accuracy": float(r["val_accuracy"]), "f1": float(r["val_f1"])}
    for key in TRANSFORMERS:
        m = _read_json(BERT_RUNS_DIR / resolve_run(key)["run_id"] / "metrics_val.json")
        ref[key] = {"accuracy": float(m["accuracy"]), "f1": float(m["f1"])}
    return ref


# =========================================================================== validation gate
def check_validation_reproduction() -> dict[str, Any]:
    """Re-predict the validation split with `src.inference` and compare with the stored results.

    Loads only train/val (never test). Saves `validation_reproduction.json`; returns the table.
    """
    import torch

    val = load_splits(("train", "val"))["val"]
    ids = val["review_id"].to_numpy()
    rows: list[dict[str, Any]] = []

    stored_b = pd.read_parquet(BASELINES_RESULTS_DIR / "val_predictions.parquet")
    base_csv = pd.read_csv(BASELINES_RESULTS_DIR / "baseline_results.csv", encoding="utf-8")
    base_csv = base_csv.set_index("model")
    for key in BASELINES:
        pipe = load_baseline(key)
        pred, score = predict_baseline(pipe, val["text"].tolist())
        ours = pd.DataFrame({"review_id": ids, "pred": pred, "score": score})
        j = ours.merge(
            stored_b[["review_id", "label", f"pred_{key}", f"score_{key}"]],
            on="review_id", how="inner", validate="one_to_one",
        )  # fmt: skip
        assert len(j) == len(val), "validation join lost rows"
        m = classification_metrics(val["label"].to_numpy(), pred, score)
        agree = float((j["pred"] == j[f"pred_{key}"]).mean())
        d_acc = m["accuracy"] - round(float(base_csv.loc[key, "val_accuracy"]), 4)
        d_f1 = m["f1"] - round(float(base_csv.loc[key, "val_f1"]), 4)
        checks = {
            "pred_identical": agree == 1.0,
            "accuracy_equal_4dp": abs(d_acc) < 5e-5,
            "f1_equal_4dp": abs(d_f1) < 5e-5,
        }
        rows.append({
            "model": key, "kind": "baseline", "n": len(j), "agreement": agree,
            "accuracy": m["accuracy"], "stored_accuracy": float(base_csv.loc[key, "val_accuracy"]),
            "delta_accuracy": round(d_acc, 4),
            "f1": m["f1"], "stored_f1": float(base_csv.loc[key, "val_f1"]),
            "delta_f1": round(d_f1, 4),
            "max_abs_score_diff": float((j["score"] - j[f"score_{key}"]).abs().max()),
            "n_tokens_identical": None, "checks": checks, "passed": all(checks.values()),
        })  # fmt: skip
        log.info("gate %s: agreement=%.5f acc=%.4f f1=%.4f", key, agree, m["accuracy"], m["f1"])

    for key in TRANSFORMERS:
        model, tok, info = load_transformer(key, "cuda")
        pred, prob, ntok = predict_transformer(
            model, tok, val["text_clean"].tolist(), info["max_len"], info["strategy"],
            INFER_BATCH_GPU, "cuda", True,
        )  # fmt: skip
        del model
        _free_cuda()
        run_dir = BERT_RUNS_DIR / info["run_id"]
        stored = pd.read_parquet(run_dir / "val_predictions.parquet")
        sm = _read_json(run_dir / "metrics_val.json")
        ours = pd.DataFrame({"review_id": ids, "pred": pred, "prob": prob, "n_tokens": ntok})
        j = ours.merge(stored, on="review_id", how="inner", validate="one_to_one",
                       suffixes=("", "_stored"))  # fmt: skip
        assert len(j) == len(val), "validation join lost rows"
        labels = val.set_index("review_id")["label"]
        assert (j["label"].to_numpy() == labels.loc[j["review_id"]].to_numpy()).all(), "label mismatch"
        m = classification_metrics(j["label"].to_numpy(), j["pred"].to_numpy(), j["prob"].to_numpy())
        agree = float((j["pred"] == j["pred_stored"]).mean())
        d_acc = m["accuracy"] - float(sm["accuracy"])
        d_f1 = m["f1"] - float(sm["f1"])
        ntok_same = bool((j["n_tokens"] == j["n_tokens_stored"]).all())
        checks = {
            f"agreement>={GATE_MIN_AGREEMENT}": agree >= GATE_MIN_AGREEMENT,
            f"|d_accuracy|<={GATE_MAX_DELTA}": abs(d_acc) <= GATE_MAX_DELTA + 1e-12,
            f"|d_f1|<={GATE_MAX_DELTA}": abs(d_f1) <= GATE_MAX_DELTA + 1e-12,
            "n_tokens_identical": ntok_same,
        }
        rows.append({
            "model": key, "kind": "transformer", "run_id": info["run_id"], "n": len(j),
            "agreement": agree, "n_disagree": int((j["pred"] != j["pred_stored"]).sum()),
            "accuracy": m["accuracy"], "stored_accuracy": float(sm["accuracy"]),
            "delta_accuracy": round(d_acc, 4),
            "f1": m["f1"], "stored_f1": float(sm["f1"]), "delta_f1": round(d_f1, 4),
            "max_abs_prob_diff": float((j["prob"] - j["prob_pos"]).abs().max()),
            "n_tokens_identical": ntok_same, "checks": checks, "passed": all(checks.values()),
        })  # fmt: skip
        log.info("gate %s: agreement=%.5f acc=%.4f f1=%.4f", key, agree, m["accuracy"], m["f1"])

    result = {
        "timestamp_utc": _utc_now(),
        "split": "val",
        "versions": _versions(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "tolerances": {"transformer_min_agreement": GATE_MIN_AGREEMENT,
                       "transformer_max_abs_delta": GATE_MAX_DELTA,
                       "baseline": "pred identical; acc/F1 equal at 4 decimals"},
        "passed": all(r["passed"] for r in rows),
        "models": rows,
    }  # fmt: skip
    _write_json(TEST_RESULTS_DIR / "validation_reproduction.json", result)
    return result


def format_gate_table(result: dict[str, Any]) -> str:
    head = f"{'model':<11}{'agree':>9}{'acc':>8}{'stored':>8}{'F1':>8}{'stored':>8}  ntok  pass"
    lines = [head]
    for r in result["models"]:
        nt = {None: "  -", True: " ok", False: "BAD"}[r["n_tokens_identical"]]
        lines.append(
            f"{r['model']:<11}{r['agreement']:>9.5f}{r['accuracy']:>8.4f}{r['stored_accuracy']:>8.4f}"
            f"{r['f1']:>8.4f}{r['stored_f1']:>8.4f}  {nt}  {'PASS' if r['passed'] else 'FAIL'}"
        )
    lines.append(f"GATE: {'PASSED' if result['passed'] else 'FAILED'}")
    return "\n".join(lines)


# =========================================================================== the test run
def _gpu_predict(key: str, texts: list[str]) -> dict[str, Any]:
    """Load a transformer on the GPU and predict (timed full pass, tokenisation included)."""
    import torch

    model, tok, info = load_transformer(key, "cuda")
    n_params = n_learned_weights(model)
    # untimed warm-up on one batch (CUDA/cuBLAS init); its output is discarded
    predict_transformer(model, tok, texts[:INFER_BATCH_GPU], info["max_len"], info["strategy"],
                        INFER_BATCH_GPU, "cuda", True)  # fmt: skip
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pred, prob, ntok = predict_transformer(
        model, tok, texts, info["max_len"], info["strategy"], INFER_BATCH_GPU, "cuda", True
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    del model
    _free_cuda()
    log.info("%s: %d reviews in %.1f s on GPU", key, len(texts), elapsed)
    return {"pred": pred, "score": prob, "n_tokens": ntok, "n_weights": n_params, "info": info,
            "gpu_ms_per_1k": elapsed / len(texts) * 1e6}  # fmt: skip


def _cpu_timing(test_df: pd.DataFrame) -> tuple[dict[str, float], int]:
    """ms per 1k reviews on CPU (single process, preprocessing included). Predictions discarded."""
    import torch

    sub = make_debug_subset(test_df, CPU_TIMING_N, seed=SEED)
    raw, clean = sub["text"].tolist(), sub["text_clean"].tolist()
    out: dict[str, float] = {}
    for key in BASELINES:
        pipe = load_baseline(key)
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            predict_baseline(pipe, raw)
            times.append(time.perf_counter() - t0)
        out[key] = float(np.median(times)) / len(raw) * 1e6
        log.info("cpu timing %s: %.1f ms/1k", key, out[key])
    for key in TRANSFORMERS:
        model, tok, info = load_transformer(key, "cpu")
        predict_transformer(model, tok, clean[:INFER_BATCH_CPU], info["max_len"], info["strategy"],
                            INFER_BATCH_CPU, "cpu", False)  # fmt: skip
        t0 = time.perf_counter()
        predict_transformer(model, tok, clean, info["max_len"], info["strategy"],
                            INFER_BATCH_CPU, "cpu", False)  # fmt: skip
        out[key] = (time.perf_counter() - t0) / len(clean) * 1e6
        del model
        log.info("cpu timing %s: %.1f ms/1k", key, out[key])
    return out, torch.get_num_threads()


def run_test_evaluation(force: bool = False) -> None:
    """The one test run. See module docstring and tasks 5.1-5.10 of the Phase 4A protocol."""
    import torch

    # 1. guard
    if TEST_DONE_MARKER.exists() and not force:
        log.error("Test evaluation already done (%s). Results are in %s. Refusing to run again.",
                  TEST_DONE_MARKER, TEST_RESULTS_DIR)  # fmt: skip
        raise SystemExit(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; the transformer test pass needs the GPU")
    ensure_dirs()
    written: list[str] = []

    def rel(p: Path) -> str:
        return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)

    # 2. fingerprints + data
    fps = model_fingerprints()
    log.info("fingerprints: %s", json.dumps(fps))
    splits = load_splits(("train", "val", "test"))
    test = splits["test"].reset_index(drop=True)
    assert len(test) == 25_000 and test["review_id"].is_unique, "unexpected test split"
    assert test["label"].value_counts().to_dict() == {0: 12_500, 1: 12_500}, "test not balanced"
    overlap = train_overlap_mask(test, splits["train"], splits["val"])
    manifest = _read_json(ROOT / "results" / "data_split_manifest.json")
    expected = int(manifest["dedupe"]["train_test_overlap_rows"])
    if int(overlap.sum()) != expected:
        raise RuntimeError(f"overlap mask finds {int(overlap.sum())} rows, manifest says {expected}")
    log.info("test rows: %d; train/val overlap rows: %d", len(test), int(overlap.sum()))
    del splits

    # 3. predictions
    preds: dict[str, dict[str, Any]] = {}
    n_weights: dict[str, int] = {}
    raw = test["text"].tolist()
    for key in BASELINES:
        pipe = load_baseline(key)
        n_weights[key] = n_learned_weights(pipe)
        pred, score = predict_baseline(pipe, raw)
        preds[key] = {"pred": pred, "score": score}
        log.info("%s predicted", key)
    infos: dict[str, dict[str, Any]] = {}
    gpu_ms: dict[str, float] = {}
    clean = test["text_clean"].tolist()
    ntok_by_model: dict[str, np.ndarray] = {}
    for key in TRANSFORMERS:
        r = _gpu_predict(key, clean)
        preds[key] = {"pred": r["pred"], "score": r["score"]}
        infos[key] = {k: (str(v) if isinstance(v, Path) else v) for k, v in r["info"].items()}
        gpu_ms[key] = r["gpu_ms_per_1k"]
        n_weights[key] = r["n_weights"]
        ntok_by_model[key] = r["n_tokens"]
    if not np.array_equal(ntok_by_model["bert"], ntok_by_model["distilbert"]):
        log.warning("n_tokens differ between the BERT and DistilBERT tokenizers")

    # 4. test_predictions.parquet (joined on review_id)
    df = test[["review_id", "label"]].copy()
    df["n_tokens"] = ntok_by_model["bert"]
    df["in_train_overlap"] = overlap
    for key in PHASE4_MODELS:
        part = pd.DataFrame({"review_id": test["review_id"].to_numpy(),
                             f"pred_{key}": preds[key]["pred"].astype(int),
                             f"score_{key}": preds[key]["score"].astype(float)})  # fmt: skip
        df = df.merge(part, on="review_id", how="left", validate="one_to_one")
    assert len(df) == 25_000 and df["review_id"].is_unique and not df.isna().any().any()
    assert (df["review_id"].to_numpy() == test["review_id"].to_numpy()).all()
    p = TEST_RESULTS_DIR / "test_predictions.parquet"
    df.to_parquet(p, index=False)
    written.append(rel(p))

    # 5. metrics
    y = df["label"].to_numpy()
    ref = _val_reference()
    metric_rows: list[dict[str, Any]] = []
    metric_json: dict[str, Any] = {}
    for key in PHASE4_MODELS:
        pr, sc = df[f"pred_{key}"].to_numpy(), df[f"score_{key}"].to_numpy()
        m = classification_metrics(y, pr, sc)
        a_lo, a_hi = bootstrap_ci(y, pr, "accuracy")
        f_lo, f_hi = bootstrap_ci(y, pr, "f1")
        row = {
            "model": key, "display_name": MODEL_DISPLAY_NAMES[key],
            "accuracy": m["accuracy"], "accuracy_ci_low": round(a_lo, 4),
            "accuracy_ci_high": round(a_hi, 4), "precision": m["precision"],
            "recall": m["recall"], "f1": m["f1"], "f1_ci_low": round(f_lo, 4),
            "f1_ci_high": round(f_hi, 4), "roc_auc": m["roc_auc"],
            "val_accuracy": ref[key]["accuracy"], "val_f1": ref[key]["f1"],
            "delta_accuracy": round(m["accuracy"] - ref[key]["accuracy"], 4),
            "delta_f1": round(m["f1"] - ref[key]["f1"], 4),
        }  # fmt: skip
        metric_rows.append(row)
        metric_json[key] = {**row, "confusion_matrix": m["confusion_matrix"], "n": m["n"]}
        log.info("TEST %s: acc=%.4f [%.4f, %.4f] f1=%.4f auc=%.4f (val acc %.4f)", key,
                 m["accuracy"], a_lo, a_hi, m["f1"], m["roc_auc"], ref[key]["accuracy"])  # fmt: skip
    p = TEST_RESULTS_DIR / "test_metrics.csv"
    pd.DataFrame(metric_rows).to_csv(p, index=False, encoding="utf-8")
    written.append(rel(p))
    p = TEST_RESULTS_DIR / "test_metrics.json"
    _write_json(p, {"decision_rule": DECISION_RULE, "n_bootstrap": N_BOOTSTRAP, "seed": SEED,
                    "models": metric_json})  # fmt: skip
    written.append(rel(p))

    # 6. significance
    others = ("distilbert", "svm", "lr", "nb")
    mc = {k: mcnemar_exact(y, df["pred_bert"].to_numpy(), df[f"pred_{k}"].to_numpy())
          for k in others}  # fmt: skip
    adj = holm({k: v["p_value"] for k, v in mc.items()})
    sig_rows: list[dict[str, Any]] = []
    for k in others:
        sig_rows.append({"kind": "mcnemar_exact", "comparison": f"bert vs {k}",
                         "b_bert_only_correct": mc[k]["b"], "c_other_only_correct": mc[k]["c"],
                         "n_discordant": mc[k]["n_discordant"], "p_value": mc[k]["p_value"],
                         "p_holm": adj[k]})  # fmt: skip
    boots = {}
    for k in ("svm", "distilbert"):
        d = paired_bootstrap_diff(y, df["pred_bert"].to_numpy(), df[f"pred_{k}"].to_numpy(), "f1")
        boots[k] = d
        sig_rows.append({"kind": "paired_bootstrap_f1_diff", "comparison": f"bert - {k}",
                         "point_diff": d["point_diff"], "mean_diff": d["mean_diff"],
                         "ci_low": d["ci_low"], "ci_high": d["ci_high"],
                         "share_le_0": d["share_le_0"]})  # fmt: skip
        log.info("F1 bert - %s: %.4f [%.4f, %.4f]", k, d["point_diff"], d["ci_low"], d["ci_high"])
    p = TEST_RESULTS_DIR / "significance.csv"
    pd.DataFrame(sig_rows).to_csv(p, index=False, encoding="utf-8")
    written.append(rel(p))
    p = TEST_RESULTS_DIR / "significance.json"
    _write_json(p, {"mcnemar_exact": mc, "holm_adjusted": adj, "paired_bootstrap_f1": boots,
                    "holm_family": [f"bert vs {k}" for k in others]})  # fmt: skip
    written.append(rel(p))

    # 7. overlap sensitivity
    keep = ~df["in_train_overlap"].to_numpy()
    ov_rows = []
    for key in PHASE4_MODELS:
        pr, sc = df[f"pred_{key}"].to_numpy()[keep], df[f"score_{key}"].to_numpy()[keep]
        m = classification_metrics(y[keep], pr, sc)
        full = next(r for r in metric_rows if r["model"] == key)
        ov_rows.append({"model": key, "display_name": MODEL_DISPLAY_NAMES[key],
                        "n_total": len(y), "n_removed": int((~keep).sum()), "n_kept": int(keep.sum()),
                        "accuracy": m["accuracy"], "f1": m["f1"],
                        "accuracy_all": full["accuracy"], "f1_all": full["f1"]})  # fmt: skip
    p = TEST_RESULTS_DIR / "overlap_sensitivity.csv"
    pd.DataFrame(ov_rows).to_csv(p, index=False, encoding="utf-8")
    written.append(rel(p))

    # 8. CPU timing (predictions discarded)
    cpu_ms, n_threads = _cpu_timing(test)

    # 9. efficiency
    eff_rows = []
    gpu_name = torch.cuda.get_device_name(0)
    for key in PHASE4_MODELS:
        if key in TRANSFORMERS:
            run_dir = BERT_RUNS_DIR / infos[key]["run_id"]
            mv = _read_json(run_dir / "metrics_val.json")
            hw = f"GPU: {_read_json(run_dir / 'config.json').get('gpu', gpu_name)}, fp16"
            train_s, size = mv["train_time_s"], mv["model_size_mb"]
        else:
            rj = _read_json(BASELINES_RESULTS_DIR / f"{key}_results.json")
            hw = f"CPU: {rj['cpu']}"
            train_s, size = rj["timing"]["train_time_s"], rj["model_size_mb"]
        eff_rows.append({
            "model": key, "display_name": MODEL_DISPLAY_NAMES[key], "train_time_s": train_s,
            "train_hardware": hw, "gpu_ms_per_1k": round(gpu_ms[key], 1) if key in gpu_ms else "",
            "cpu_ms_per_1k": round(cpu_ms[key], 1), "model_size_mb": size,
            "n_learned_weights": n_weights[key],
        })  # fmt: skip
    p = TEST_RESULTS_DIR / "efficiency.csv"
    pd.DataFrame(eff_rows).to_csv(p, index=False, encoding="utf-8")
    written.append(rel(p))

    # 10. marker (LAST)
    marker = {
        "timestamp_utc": _utc_now(),
        "git_commit": _git_commit(),
        "versions": _versions(),
        "gpu": gpu_name,
        "cpu": _cpu_name(),
        "cpu_platform_processor": platform.processor(),
        "cpu_threads_torch": n_threads,
        "model_fingerprints": fps,
        "run_ids": {k: infos[k]["run_id"] for k in TRANSFORMERS},
        "transformer_settings": {k: {"max_len": infos[k]["max_len"], "strategy": infos[k]["strategy"],
                                     "batch_gpu": INFER_BATCH_GPU, "fp16": True}
                                 for k in TRANSFORMERS},
        "decision_rule": DECISION_RULE,
        "forced_rerun": bool(force),
        "files_written": [*written, rel(TEST_DONE_MARKER)],
    }
    _write_json(TEST_DONE_MARKER, marker)
    log.info("DONE. Marker written: %s", TEST_DONE_MARKER)


# =========================================================================== CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--check-val", action="store_true", help="validation reproduction gate only")
    ap.add_argument("--force", action="store_true", help="re-run even if the done marker exists")
    args = ap.parse_args(argv)
    ensure_dirs()
    _setup_logging()
    if args.check_val:
        result = check_validation_reproduction()
        log.info("\n%s", format_gate_table(result))
        return 0 if result["passed"] else 1
    run_test_evaluation(force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
