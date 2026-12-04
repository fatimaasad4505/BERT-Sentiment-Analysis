import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.baselines as bl
from src.baselines import (
    EXPERIMENT_COLUMNS,
    VECTORIZER_DEFAULTS,
    build_pipeline,
    log_experiment,
    run_baselines,
    top_coefficients,
)
from src.config import EXPERIMENTS_LOG, PROCESSED_DIR, RESULTS_DIR
from src.data import load_splits


def test_load_splits_subset_keys():
    if not all((PROCESSED_DIR / f"{s}.parquet").exists() for s in ("train", "val")):
        pytest.skip("processed parquet files missing")
    assert set(load_splits(("train", "val"))) == {"train", "val"}


def test_load_splits_unknown_name():
    with pytest.raises(ValueError):
        load_splits(("train", "bogus"))


def test_build_pipeline_defaults_and_unknown():
    tfidf = build_pipeline("lr").named_steps["tfidf"]
    for k, v in VECTORIZER_DEFAULTS.items():
        assert getattr(tfidf, k) == v
    with pytest.raises(ValueError):
        build_pipeline("xgb")


def test_top_coefficients_toy():
    X = ["good great fun"] * 5 + ["bad awful boring"] * 5
    y = np.array([1] * 5 + [0] * 5)
    pipe = build_pipeline("lr").set_params(tfidf__min_df=1).fit(X, y)
    df = top_coefficients(pipe, n=3)
    assert list(df.columns) == ["feature", "coefficient", "direction"]
    assert (df["direction"] == "positive").sum() == 3 and (df["direction"] == "negative").sum() == 3
    pos = set(df[df.direction == "positive"]["feature"])
    neg = set(df[df.direction == "negative"]["feature"])
    assert {"good", "great"} <= pos and {"bad", "awful"} <= neg


def test_log_experiment(tmp_path):
    p = tmp_path / "log.csv"
    log_experiment({"run_id": "a", "model": "nb", "val_f1": 0.5}, p)
    log_experiment({"run_id": "b", "model": "lr"}, p)
    log_experiment({"run_id": "a", "model": "nb", "val_f1": 0.9}, p)
    text = p.read_text(encoding="utf-8")
    assert text.count("run_id,timestamp_utc") == 1
    rows = list(csv.DictReader(text.splitlines()))
    assert list(rows[0].keys()) == EXPERIMENT_COLUMNS
    assert [r["run_id"] for r in rows] == ["b", "a"]
    assert rows[1]["val_f1"] == "0.9"


def _synthetic(n: int, prefix: str) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    pos = ["great", "wonderful", "excellent", "loved", "brilliant", "fun"]
    neg = ["awful", "terrible", "boring", "hated", "dull", "waste"]
    filler = ["movie", "plot", "actor", "scene", "story", "film", "cast", "ending"]
    rows = []
    for i in range(n):
        label = i % 2
        words = list(rng.choice(pos if label else neg, 4)) + list(rng.choice(filler, 6))
        rng.shuffle(words)
        rows.append((f"{prefix}_{i:05d}", " ".join(words) + " <br /> not bad", label))
    df = pd.DataFrame(rows, columns=["review_id", "text", "label"])
    df["text_clean"] = df["text"]
    return df[["review_id", "text", "text_clean", "label"]]


def test_run_baselines_end_to_end(tmp_path, monkeypatch):
    calls = []

    def fake_load(splits=("train", "val", "test")):
        calls.append(tuple(splits))
        data = {"train": _synthetic(200, "train"), "val": _synthetic(40, "val")}
        return {s: data[s] for s in splits}

    monkeypatch.setattr(bl, "load_splits", fake_load)
    log_before = EXPERIMENTS_LOG.read_bytes() if EXPERIMENTS_LOG.exists() else None
    real_before = sorted(p.name for p in (RESULTS_DIR / "baselines").glob("*")) if (
        RESULTS_DIR / "baselines").exists() else None

    res = run_baselines(("nb", "lr", "svm"), n_jobs=1, cv_folds=2, out_root=tmp_path)
    assert calls == [("train", "val")]
    assert set(res) == {"nb", "lr", "svm"}

    rd, md = tmp_path / "results" / "baselines", tmp_path / "models" / "baselines"
    for k in ("nb", "lr", "svm"):
        assert (md / f"{k}.joblib").exists()
        assert (rd / f"{k}_results.json").exists()
        assert (rd / f"cv_results_{k}.csv").exists()
    for k in ("lr", "svm"):
        assert (rd / f"top_features_{k}.csv").exists()
    assert (rd / "baseline_results.csv").exists()
    vp = pd.read_parquet(rd / "val_predictions.parquet")
    assert list(vp.columns) == [
        "review_id", "label", "pred_nb", "score_nb", "pred_lr", "score_lr",
        "pred_svm", "score_svm",
    ]  # fmt: skip
    assert len(vp) == 40
    assert not (tmp_path / "data" / "cache").exists()

    # nothing leaked into the real project dirs / log
    log_after = EXPERIMENTS_LOG.read_bytes() if EXPERIMENTS_LOG.exists() else None
    assert log_before == log_after
    real_after = sorted(p.name for p in (RESULTS_DIR / "baselines").glob("*")) if (
        RESULTS_DIR / "baselines").exists() else None
    assert real_before == real_after


def test_baselines_never_references_test_split():
    src = Path(bl.__file__).read_text(encoding="utf-8")
    assert not re.search(r"""['"]test['"]""", src)
    for call in re.findall(r"load_splits\([^)]*\)", src):
        assert "test" not in call or call.startswith("load_splits(splits")


def test_ngram_gain_and_load_cv_frame(tmp_path):
    import pandas as pd

    from src.baselines import load_cv_frame, ngram_gain

    df = pd.DataFrame({
        "param_clf__C": [0.1, 1.0, 0.1, 1.0],
        "param_tfidf__ngram_range": ["(1, 1)", "(1, 1)", "(1, 2)", "(1, 2)"],
        "mean_test_f1": [0.85, 0.88, 0.87, 0.90],
    })
    p = tmp_path / "cv.csv"
    df.to_csv(p, index=False, encoding="utf-8")
    cv = load_cv_frame(p)
    assert cv["reg"].tolist() == [0.1, 1.0, 0.1, 1.0]
    g = ngram_gain(cv)
    assert g["best_unigram_f1"] == 0.88 and g["best_bigram_f1"] == 0.90
    assert round(g["gain"], 4) == 0.02
