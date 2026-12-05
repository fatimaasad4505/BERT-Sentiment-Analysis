import json

import numpy as np
import pandas as pd
import pytest

from src.bert_analysis import (
    build_results_table,
    load_curves,
    load_predictions,
    load_runs,
    verify_run,
)


def _make_run(root, run_id, f1=0.9, with_metrics=True):
    d = root / run_id
    d.mkdir(parents=True)
    cfg = {"model_key": "bert", "strategy": "head", "max_len": 256, "lr": 2e-5, "seed": 42,
           "n_train": None, "run_id": run_id, "schedule": {"total_steps": 8}}
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    hist = [
        {"loss": 0.7, "epoch": 0.5, "step": 2},
        {"eval_loss": 0.5, "eval_f1": 0.8, "epoch": 1.0, "step": 4},
        {"loss": 0.3, "epoch": 1.5, "step": 6},
        {"eval_loss": 0.4, "eval_f1": f1, "epoch": 2.0, "step": 8},
        {"train_runtime": 1.0, "epoch": 2.0, "step": 8},  # final summary row
    ]
    (d / "log_history.json").write_text(json.dumps(hist), encoding="utf-8")
    if with_metrics:
        m = {"accuracy": 0.75, "f1": 0.8, "confusion_matrix": [[1, 1], [0, 2]], "n_train": 100,
             "best_epoch": 2.0}
        (d / "metrics_val.json").write_text(json.dumps(m), encoding="utf-8")


def test_load_runs_merges_config_and_metrics(tmp_path):
    _make_run(tmp_path, "b")
    _make_run(tmp_path, "a")
    _make_run(tmp_path, "unfinished", with_metrics=False)
    df = load_runs(tmp_path)
    assert list(df["run_id"]) == ["a", "b"]  # sorted, unfinished run skipped
    row = df.iloc[0]
    assert row["strategy"] == "head" and row["accuracy"] == 0.75
    assert row["n_train"] == 100  # metrics override the null in config
    assert "schedule" not in df and "confusion_matrix" not in df


def test_load_curves_columns_and_nan(tmp_path):
    _make_run(tmp_path, "r")
    c = load_curves("r", tmp_path)
    assert list(c.columns) == ["step", "epoch", "train_loss", "val_loss", "val_f1"]
    assert list(c["step"]) == [2, 4, 6, 8]  # summary row without eval/loss is merged into step 8
    assert c.loc[c["step"] == 2, "train_loss"].item() == 0.7
    assert np.isnan(c.loc[c["step"] == 2, "val_f1"].item())
    assert c.loc[c["step"] == 8, "val_f1"].item() == 0.9


def test_build_results_table_columns(tmp_path):
    _make_run(tmp_path, "r")
    runs = load_runs(tmp_path)
    for c in ("precision", "recall", "roc_auc", "train_time_s", "val_inference_ms_per_1k_gpu",
              "peak_vram_gb", "model_size_mb"):
        runs[c] = 1.0
    t = build_results_table(runs)
    assert t.columns[:4].tolist() == ["run_id", "model", "strategy", "n_train"]
    assert t.loc[0, "val_f1"] == 0.8


def test_load_predictions_aligns_on_review_id(tmp_path):
    _make_run(tmp_path, "r")
    val = pd.DataFrame({"review_id": ["v0", "v1", "v2", "v3"], "text_clean": list("abcd"),
                        "label": [0, 1, 1, 1]})
    preds = pd.DataFrame({"review_id": ["v3", "v2", "v1", "v0"], "label": [1, 1, 1, 0],
                          "pred": [1, 1, 0, 0], "prob_pos": [0.9, 0.8, 0.2, 0.1],
                          "n_tokens": [5, 6, 7, 8]})
    preds.to_parquet(tmp_path / "r" / "val_predictions.parquet")
    m = load_predictions("r", val, tmp_path)
    assert list(m["review_id"]) == ["v0", "v1", "v2", "v3"]  # shuffled file realigned by id
    assert list(m["pred"]) == [0, 0, 1, 1]
    assert verify_run("r", val, tmp_path) == {"accuracy": 0.75, "f1": 0.8}


def test_load_predictions_rejects_missing_ids(tmp_path):
    _make_run(tmp_path, "r")
    val = pd.DataFrame({"review_id": ["v0", "v1"], "text_clean": ["a", "b"], "label": [0, 1]})
    pd.DataFrame({"review_id": ["v0"], "label": [0], "pred": [0], "prob_pos": [0.1],
                  "n_tokens": [3]}).to_parquet(tmp_path / "r" / "val_predictions.parquet")
    with pytest.raises(AssertionError):
        load_predictions("r", val, tmp_path)
