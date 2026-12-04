"""Classical TF-IDF baselines (NB / LR / linear SVM): pipeline, CV tuning, timing, artefacts.

Phase 2 rules: only the train and val splits are ever loaded; hyperparameters are chosen by
5-fold CV on train (binary F1); validation only reports the already-selected models.
Pipelines expect text already passed through `clean_classical` (see `prepare_classical_text`).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import statistics
import subprocess
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    CV_FOLDS,
    EXPERIMENTS_LOG,
    MODEL_DISPLAY_NAMES,
    ROOT,
    SEED,
)
from src.data import clean_classical, load_splits, make_debug_subset
from src.evaluate import classification_metrics, positive_scores

MODEL_KEYS: tuple[str, ...] = ("nb", "lr", "svm")

VECTORIZER_DEFAULTS: dict[str, Any] = {
    "lowercase": False,
    "max_features": 50_000,
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
    "dtype": np.float32,
}

PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "nb": {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "clf__alpha": [0.1, 0.3, 1.0],
    },
    "lr": {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.25, 1.0, 4.0, 16.0],
    },
    "svm": {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.03, 0.1, 0.3, 1.0],
    },
}

EXPERIMENT_COLUMNS: list[str] = [
    "run_id", "timestamp_utc", "phase", "model", "params_json", "n_train", "n_val",
    "val_accuracy", "val_precision", "val_recall", "val_f1", "val_roc_auc",
    "train_time_s", "predict_ms_per_1k", "model_size_mb", "git_commit", "notes",
]  # fmt: skip

VAL_PRED_COLUMNS: list[str] = ["review_id", "label"] + [
    f"{p}_{k}" for k in MODEL_KEYS for p in ("pred", "score")
]


def _estimator(model_key: str) -> Any:
    if model_key == "nb":
        return MultinomialNB()
    if model_key == "lr":
        return LogisticRegression(solver="liblinear", max_iter=1000, random_state=SEED)
    if model_key == "svm":
        return LinearSVC(max_iter=5000, random_state=SEED)
    raise ValueError(f"Unknown model key {model_key!r}; expected one of {MODEL_KEYS}")


def build_pipeline(model_key: str, memory: Path | None = None) -> Pipeline:
    """TF-IDF + classifier pipeline. `memory` (optional) caches fitted vectorizers on disk."""
    clf = _estimator(model_key)
    return Pipeline(
        [("tfidf", TfidfVectorizer(**VECTORIZER_DEFAULTS)), ("clf", clf)],
        memory=None if memory is None else str(memory),
    )


def prepare_classical_text(df: pd.DataFrame) -> list[str]:
    """Apply `clean_classical` to the raw `text` column."""
    return [clean_classical(t) for t in df["text"]]


def tune(
    model_key: str,
    X_train: list[str],
    y_train: np.ndarray,
    n_jobs: int,
    cv_folds: int,
    cache_dir: Path,
) -> GridSearchCV:
    """Grid search with stratified k-fold CV on train; refit on F1. Adds `search_time_s_`."""
    gs = GridSearchCV(
        build_pipeline(model_key, memory=cache_dir),
        PARAM_GRIDS[model_key],
        scoring={"f1": "f1", "accuracy": "accuracy"},
        refit="f1",
        cv=StratifiedKFold(cv_folds, shuffle=True, random_state=SEED),
        n_jobs=n_jobs,
        verbose=1,
        return_train_score=True,
    )
    t0 = time.perf_counter()
    gs.fit(X_train, y_train)
    gs.search_time_s_ = round(time.perf_counter() - t0, 2)
    return gs


def time_model(
    best_params: dict[str, Any],
    model_key: str,
    X_train: list[str],
    y_train: np.ndarray,
    raw_val_texts: list[str],
    X_val: list[str],
) -> tuple[dict[str, Any], Pipeline]:
    """Single-process timings (medians) plus the last fitted pipeline as the final model."""
    n_val = len(X_val)
    fit_times: list[float] = []
    pipe: Pipeline | None = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            pipe = build_pipeline(model_key).set_params(**best_params)
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            fit_times.append(time.perf_counter() - t0)
    assert pipe is not None

    pre_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        for t in raw_val_texts:
            clean_classical(t)
        pre_times.append(time.perf_counter() - t0)

    pred_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        pipe.predict(X_val)
        pred_times.append(time.perf_counter() - t0)

    pre_ms = statistics.median(pre_times) * 1e6 / len(raw_val_texts)
    pred_ms = statistics.median(pred_times) * 1e6 / n_val
    timing = {
        "train_time_s": round(statistics.median(fit_times), 3),
        "preprocess_ms_per_1k": round(pre_ms, 2),
        "predict_ms_per_1k": round(pred_ms, 2),
        "total_ms_per_1k": round(pre_ms + pred_ms, 2),
        "final_fit_warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught}),
    }
    return timing, pipe


def top_coefficients(pipeline: Pipeline, n: int = 25) -> pd.DataFrame:
    """n most positive then n most negative coefficients (each by |coef| descending)."""
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    coef = np.ravel(pipeline.named_steps["clf"].coef_)
    df = pd.DataFrame({"feature": names, "coefficient": coef})
    pos = df[df["coefficient"] > 0].nlargest(n, "coefficient").assign(direction="positive")
    neg = df[df["coefficient"] < 0].nsmallest(n, "coefficient").assign(direction="negative")
    return pd.concat([pos, neg], ignore_index=True)


def _git_commit() -> str:
    try:
        run = lambda *a: subprocess.run(
            ["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True
        ).stdout.strip()
        commit = run("rev-parse", "--short", "HEAD")
        return commit + ("-dirty" if run("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def log_experiment(row: dict[str, Any], path: Path = EXPERIMENTS_LOG) -> None:
    """Append (or replace by run_id) one row in the shared experiments CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = {c: ("" if row.get(c) is None else row.get(c)) for c in EXPERIMENT_COLUMNS}
    rows: list[dict[str, Any]] = []
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["run_id"] != new["run_id"]]
    rows.append(new)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EXPERIMENT_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _cv_results_frame(gs: GridSearchCV) -> pd.DataFrame:
    df = pd.DataFrame(gs.cv_results_)
    df["params"] = [json.dumps(p, sort_keys=True) for p in gs.cv_results_["params"]]
    for c in [c for c in df.columns if c.startswith("param_")]:
        df[c] = df[c].astype(str)
    return df


def _write_json(path: Path, obj: Any) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _merge_val_predictions(path: Path, base: pd.DataFrame, new_cols: dict[str, Any]) -> None:
    out = base[["review_id", "label"]].copy()
    if path.exists():
        old = pd.read_parquet(path)
        if (old["review_id"].tolist() == out["review_id"].tolist()):
            for c in old.columns:
                if c not in ("review_id", "label") and c not in new_cols:
                    out[c] = old[c].to_numpy()
    for c, v in new_cols.items():
        out[c] = v
    out = out[[c for c in VAL_PRED_COLUMNS if c in out.columns]]
    out.to_parquet(path, index=False)


def run_baselines(
    models: list[str] | tuple[str, ...] = MODEL_KEYS,
    n_jobs: int = -1,
    cv_folds: int = CV_FOLDS,
    subset: int | None = None,
    out_root: Path = ROOT,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Tune, time, evaluate on val and persist each requested baseline. Never touches test."""
    out_root = Path(out_root).resolve()
    is_real = out_root == ROOT.resolve()
    results_dir = out_root / "results" / "baselines"
    models_dir = out_root / "models" / "baselines"
    cache_dir = out_root / "data" / "cache"
    for d in (results_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    splits = load_splits(("train", "val"))
    train, val = splits["train"], splits["val"]
    if subset:
        train = make_debug_subset(train, subset)
    y_train = train["label"].to_numpy()
    y_val = val["label"].to_numpy()
    X_train = prepare_classical_text(train)
    X_val = prepare_classical_text(val)
    raw_val = val["text"].tolist()

    all_results: dict[str, dict[str, Any]] = {}
    val_cols: dict[str, Any] = {}
    try:
        for key in models:
            model_path = models_dir / f"{key}.joblib"
            json_path = results_dir / f"{key}_results.json"
            if model_path.exists() and json_path.exists() and not force:
                print(f"[{key}] saved model found; skipping (use --force to rerun)")
                all_results[key] = _read_json(json_path)
                continue

            print(f"[{key}] tuning ({cv_folds}-fold CV, n_jobs={n_jobs}) ...", flush=True)
            gs = tune(key, X_train, y_train, n_jobs, cv_folds, cache_dir)
            _cv_results_frame(gs).to_csv(
                results_dir / f"cv_results_{key}.csv", index=False, encoding="utf-8"
            )
            best_params = gs.best_params_
            timing, pipe = time_model(best_params, key, X_train, y_train, raw_val, X_val)

            pred = pipe.predict(X_val)
            score = positive_scores(pipe, X_val)
            metrics = classification_metrics(y_val, pred, score)
            val_cols[f"pred_{key}"] = pred.astype("int64")
            val_cols[f"score_{key}"] = score.astype("float64")

            joblib.dump(pipe, model_path)
            size_mb = round(model_path.stat().st_size / 1024**2, 2)
            if key in ("lr", "svm"):
                top_coefficients(pipe).to_csv(
                    results_dir / f"top_features_{key}.csv", index=False, encoding="utf-8"
                )

            i = gs.best_index_
            res = {
                "model": key,
                "best_params": {k: (list(v) if isinstance(v, tuple) else v)
                                for k, v in best_params.items()},
                "cv_f1_mean": round(float(gs.cv_results_["mean_test_f1"][i]), 4),
                "cv_f1_std": round(float(gs.cv_results_["std_test_f1"][i]), 4),
                "cv_accuracy_mean": round(float(gs.cv_results_["mean_test_accuracy"][i]), 4),
                "cv_accuracy_std": round(float(gs.cv_results_["std_test_accuracy"][i]), 4),
                "cv_folds": cv_folds,
                "n_jobs": n_jobs,
                "n_train": len(X_train),
                "n_val": len(X_val),
                "search_time_s": gs.search_time_s_,
                "timing": timing,
                "val_metrics": metrics,
                "vocab_size": len(pipe.named_steps["tfidf"].vocabulary_),
                "model_size_mb": size_mb,
                "cpu": platform.processor(),
                "sklearn_version": sklearn.__version__,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }  # fmt: skip
            _write_json(json_path, res)
            all_results[key] = res
            if is_real:
                m = metrics
                log_experiment({
                    "run_id": f"p2_{key}",
                    "timestamp_utc": res["timestamp_utc"],
                    "phase": "2",
                    "model": key,
                    "params_json": json.dumps(res["best_params"], sort_keys=True),
                    "n_train": res["n_train"], "n_val": res["n_val"],
                    "val_accuracy": m["accuracy"], "val_precision": m["precision"],
                    "val_recall": m["recall"], "val_f1": m["f1"], "val_roc_auc": m["roc_auc"],
                    "train_time_s": timing["train_time_s"],
                    "predict_ms_per_1k": timing["predict_ms_per_1k"],
                    "model_size_mb": size_mb,
                    "git_commit": _git_commit(),
                    "notes": f"cv_f1={res['cv_f1_mean']}+-{res['cv_f1_std']}",
                })  # fmt: skip
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    if val_cols:
        _merge_val_predictions(results_dir / "val_predictions.parquet", val, val_cols)

    rows = []
    for key in MODEL_KEYS:
        jp = results_dir / f"{key}_results.json"
        if not jp.exists():
            continue
        r = _read_json(jp)
        m = r["val_metrics"]
        rows.append({
            "model": key,
            "display_name": MODEL_DISPLAY_NAMES[key],
            "best_params": json.dumps(r["best_params"], sort_keys=True),
            "cv_f1": f"{r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f}",
            "val_accuracy": m["accuracy"], "val_precision": m["precision"],
            "val_recall": m["recall"], "val_f1": m["f1"], "val_roc_auc": m["roc_auc"],
            "train_time_s": r["timing"]["train_time_s"],
            "total_ms_per_1k": r["timing"]["total_ms_per_1k"],
            "model_size_mb": r["model_size_mb"],
        })  # fmt: skip
    pd.DataFrame(rows).to_csv(results_dir / "baseline_results.csv", index=False, encoding="utf-8")
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and tune classical TF-IDF baselines.")
    parser.add_argument("--models", nargs="+", choices=MODEL_KEYS, default=list(MODEL_KEYS))
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--cv", type=int, default=CV_FOLDS)
    parser.add_argument("--subset", type=int, default=None, help="train on a stratified subset")
    parser.add_argument("--out-root", type=Path, default=ROOT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    results = run_baselines(
        args.models, args.n_jobs, args.cv, args.subset, args.out_root, args.force
    )
    print(f"\n{'model':<6}{'cv_f1':>16}{'val_acc':>9}{'val_f1':>8}{'auc':>8}{'search_s':>10}")
    for k, r in results.items():
        m = r["val_metrics"]
        cv = f"{r['cv_f1_mean']:.4f}+/-{r['cv_f1_std']:.4f}"
        print(
            f"{k:<6}{cv:>16}{m['accuracy']:>9.4f}{m['f1']:>8.4f}{m['roc_auc']:>8.4f}"
            f"{r['search_time_s']:>10.1f}"
        )


if __name__ == "__main__":
    main()
