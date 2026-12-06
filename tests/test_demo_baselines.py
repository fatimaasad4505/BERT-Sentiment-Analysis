"""Phase 5B: baselines in the demo, one interface for all models, compare-all."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import src.demo_registry as reg
import src.export_demo as ed
from src.config import DEMO_ALL_KEYS, DEMO_MODELS_DIR, MODEL_DISPLAY_NAMES, ROOT
from src.demo_baselines import (
    baseline_scores,
    explain_one_baseline,
    load_demo_baseline,
    predict_one_baseline,
)

POS = ["great film", "wonderful acting great story", "loved it wonderful", "great fun brilliant",
       "brilliant wonderful movie", "great great loved", "fun loved brilliant story", "wonderful fun film",
       "loved the great cast", "brilliant acting loved"]
NEG = ["terrible film", "awful acting terrible story", "hated it awful", "terrible bore dull",
       "dull awful movie", "terrible terrible hated", "bore hated dull story", "awful bore film",
       "hated the terrible cast", "dull acting hated"]
TEXTS, Y = POS + NEG, [1] * 10 + [0] * 10
SCORE_KIND = {"lr": "log_odds", "nb": "log_odds", "svm": "margin"}


def _fit(key: str) -> Pipeline:
    clf = {"lr": LogisticRegression(C=4.0, random_state=42), "svm": LinearSVC(C=0.3, random_state=42),
           "nb": MultinomialNB(alpha=0.3)}[key]
    return Pipeline([("tfidf", TfidfVectorizer(sublinear_tf=True)), ("clf", clf)]).fit(TEXTS, Y)


def _fake_folder(tmp_path: Path, key: str, version: str | None = None) -> Path:
    folder = tmp_path / key
    folder.mkdir()
    joblib.dump(_fit(key), folder / "model.joblib")
    info = {"model_key": key, "display_name": MODEL_DISPLAY_NAMES[key], "kind": "classical",
            "score_kind": SCORE_KIND[key], "sklearn_version": version or sklearn.__version__,
            "explain_max_words": 10, "test": {"accuracy": 0.9, "f1": 0.9}}
    (folder / "demo_config.json").write_text(json.dumps(info), encoding="utf-8")
    return folder


@pytest.fixture(params=["lr", "svm", "nb"])
def db(request, tmp_path):
    return load_demo_baseline(request.param, _fake_folder(tmp_path, request.param))


def test_baseline_scores_shapes_and_none_for_svm(db):
    pred, prob, score = baseline_scores(db, ["great film", "terrible film", "the movie"])
    assert pred.shape == score.shape == (3,)
    if db.key == "svm":
        assert prob is None
    else:
        assert prob.shape == (3,)


def test_lr_log_odds_equal_logit_of_proba(tmp_path):
    d = load_demo_baseline("lr", _fake_folder(tmp_path, "lr"))
    _, prob, score = baseline_scores(d, ["great film", "terrible film"])
    p = np.clip(prob, 1e-6, 1 - 1e-6)
    assert np.allclose(score, np.log(p / (1 - p)), atol=1e-12)


CONTRACT = {"key", "display_name", "kind", "pred", "label", "prob_pos", "score", "score_kind",
            "n_tokens", "n_words", "truncation_note", "latency_ms"}


def test_predict_one_baseline_keys_and_empty(db):
    r = predict_one_baseline(db, "Great film!")
    assert set(r) | {"key", "display_name", "kind"} == CONTRACT
    assert r["n_tokens"] is None and r["truncation_note"] == "" and r["n_words"] == 2
    assert r["score_kind"] == SCORE_KIND[db.key]
    with pytest.raises(ValueError):
        predict_one_baseline(db, "   ")


def test_wrong_sklearn_version_raises(tmp_path):
    folder = _fake_folder(tmp_path, "lr", version="0.0.1")
    with pytest.raises(RuntimeError, match=r"0\.0\.1.*requirements-demo"):
        load_demo_baseline("lr", folder)


def test_explain_one_baseline(db):
    text = "A great film, truly!"
    hl = explain_one_baseline(db, text, 10)
    assert "".join(s for s, _ in hl) == text
    scores = {s: v for s, v in hl}
    assert scores["great"] > 0
    assert scores[","] is None and scores["!"] is None and scores[" "] is None
    with pytest.raises(ValueError):
        explain_one_baseline(db, "one two three", 2)
    with pytest.raises(ValueError):
        explain_one_baseline(db, "...", 5)


def test_confidence_text():
    assert reg.confidence_text({"prob_pos": 0.9731, "score": 3.6}) == "P(positive) = 0.973"
    assert reg.confidence_text({"prob_pos": None, "score": -0.84}) == "margin = -0.84 (no probability)"
    assert reg.confidence_text({"prob_pos": None, "score": 0.84}) == "margin = +0.84 (no probability)"


class _Stub:
    def __init__(self, key, kind, label):
        self.key, self.kind, self.label = key, kind, label
        self.display_name = MODEL_DISPLAY_NAMES[key]
        self.info = {"kind": kind, "test": {"accuracy": 0.91234, "f1": 0.9}}


def _stub_models(labels):
    kinds = {"bert": "transformer", "distilbert": "transformer"}
    return {k: _Stub(k, kinds.get(k, "classical"), labels[i]) for i, k in enumerate(DEMO_ALL_KEYS)}


@pytest.fixture
def stubbed(monkeypatch):
    def fake(m, text):
        return {"key": m.key, "display_name": m.display_name, "kind": m.kind, "pred": int(m.label == "positive"),
                "label": m.label, "prob_pos": None if m.key == "svm" else 0.9, "score": -0.5,
                "score_kind": "x", "n_tokens": None, "n_words": 1, "truncation_note": "", "latency_ms": 1.234}

    monkeypatch.setattr(reg, "predict_any", fake)


def test_compare_all_order_and_columns(stubbed):
    df = reg.compare_all(_stub_models(["positive"] * 5), "x y")
    assert list(df.columns) == ["Model", "Type", "Prediction", "Confidence", "Test accuracy", "Test F1", "Time (ms)"]
    assert list(df["Model"]) == [MODEL_DISPLAY_NAMES[k] for k in DEMO_ALL_KEYS]
    assert list(df["Type"]) == ["Transformer"] * 2 + ["TF-IDF"] * 3
    assert df["Test accuracy"].iloc[0] == 0.9123 and df["Time (ms)"].iloc[0] == 1.2
    assert df["Confidence"].iloc[2].startswith("margin = -0.50")
    with pytest.raises(ValueError):
        reg.compare_all(_stub_models(["positive"] * 5), " ")


def test_agreement_sentence(stubbed):
    all_same = reg.compare_all(_stub_models(["positive"] * 5), "x")
    assert reg.agreement_sentence(all_same) == "All 5 models say Positive."
    one = reg.compare_all(_stub_models(["positive", "positive", "negative", "positive", "positive"]), "x")
    assert reg.agreement_sentence(one) == "4 of 5 models say Positive. TF-IDF + Linear SVM disagrees with BERT-base."
    bert_odd = reg.compare_all(_stub_models(["negative", "positive", "positive", "positive", "positive"]), "x")
    assert reg.agreement_sentence(bert_odd).startswith("4 of 5 models say Positive. BERT-base disagrees")


def test_export_baseline_model_copy_and_overwrite(tmp_path, monkeypatch):
    src_dir = tmp_path / "baselines"
    src_dir.mkdir()
    joblib.dump(_fit("lr"), src_dir / "lr.joblib")
    sha = ed.sha256_file(src_dir / "lr.joblib")
    marker = tmp_path / "done.json"
    marker.write_text(json.dumps({"model_fingerprints": {"lr": {"models/baselines/lr.joblib": sha}}}), encoding="utf-8")
    cols = ["accuracy", "accuracy_ci_low", "accuracy_ci_high", "precision", "recall", "f1", "f1_ci_low",
            "f1_ci_high", "roc_auc", "val_accuracy", "val_f1"]
    res = tmp_path / "test"
    res.mkdir()
    pd.DataFrame([{"model": "lr", **dict.fromkeys(cols, 0.9)}]).to_csv(res / "test_metrics.csv", index=False)
    pd.DataFrame([{"model": "lr", "cpu_ms_per_1k": 300.0, "model_size_mb": 2.0}]).to_csv(res / "efficiency.csv", index=False)
    monkeypatch.setattr(ed, "BASELINES_MODELS_DIR", src_dir)
    monkeypatch.setattr(ed, "DEMO_MODELS_DIR", tmp_path / "demo")
    monkeypatch.setattr(ed, "TEST_DONE_MARKER", marker)
    monkeypatch.setattr(ed, "TEST_RESULTS_DIR", res)
    out = ed.export_baseline_model("lr")
    assert (out / "model.joblib").read_bytes() == (src_dir / "lr.joblib").read_bytes()
    cfg = json.loads((out / "demo_config.json").read_text(encoding="utf-8"))
    assert cfg["weights_sha256"] == {"model.joblib": sha} and cfg["score_kind"] == "log_odds"
    with pytest.raises(FileExistsError):
        ed.export_baseline_model("lr")
    ed.export_baseline_model("lr", force=True)
    marker.write_text(json.dumps({"model_fingerprints": {"lr": {"models/baselines/lr.joblib": "0" * 64}}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        ed.export_baseline_model("lr", force=True)
    assert not (tmp_path / "demo" / "lr").exists()


def _imported(modules: str) -> str:
    code = (f"import sys, {modules}; print(sorted({{m.split('.')[0] for m in sys.modules}} & "
            "{'datasets','sklearn','matplotlib','seaborn','jupytext'}))")
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout.strip()


def test_import_audit_5a_modules_still_sklearn_free():
    assert _imported("src.demo_model, src.explain") == "[]"


def test_import_audit_registry():
    out = _imported("src.demo_registry")
    assert "datasets" not in out and "matplotlib" not in out and "seaborn" not in out and "jupytext" not in out


def test_phase5_sources_never_load_the_test_split():
    for name in ("export_demo.py", "demo_model.py", "demo_baselines.py", "demo_registry.py"):
        src = (ROOT / "src" / name).read_text(encoding="utf-8")
        for call in re.findall(r"load_splits\(([^)]*)\)", src):
            assert "test" not in call, f"{name}: load_splits({call})"


@pytest.mark.slow
@pytest.mark.skipif(not (DEMO_MODELS_DIR / "svm").exists(), reason="models/demo/svm not exported")
def test_real_load_any_and_compare_all():
    models = {k: reg.load_any(k) for k in DEMO_ALL_KEYS}
    df = reg.compare_all(models, "The movie was good.")
    assert len(df) == 5 and list(df["Model"]) == [MODEL_DISPLAY_NAMES[k] for k in DEMO_ALL_KEYS]
