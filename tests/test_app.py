"""Phase 5C: demo handlers (stub models), examples.json, app import, and a live app test (slow)."""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import gradio as gr
import pandas as pd
import pytest

import src.demo_app as da
from src.config import DEMO_ALL_KEYS, DEMO_MODELS_DIR, MODEL_DISPLAY_NAMES, ROOT

APP_PY = ROOT / "app" / "app.py"
EXAMPLES = ROOT / "app" / "examples.json"
TEXT = "A great film, not boring at all."


def _stub(key: str, kind: str, limit: int = 5):
    info = {"kind": kind, "explain_max_words": limit, "max_len": 256, "strategy": "head_tail",
            "cpu_ms_per_1k_phase4": 1234.0, "model_size_mb": 3.0,
            "test": {"accuracy": 0.9, "accuracy_ci_low": 0.89, "accuracy_ci_high": 0.91, "f1": 0.9, "roc_auc": 0.95}}
    return SimpleNamespace(key=key, display_name=MODEL_DISPLAY_NAMES[key], info=info)


@pytest.fixture()
def models(monkeypatch):
    ms = {"bert": _stub("bert", "transformer"), "svm": _stub("svm", "classical", 300)}

    def fake_predict(m, text):
        da.validate_text(text)
        svm = m.key == "svm"
        return {"key": m.key, "display_name": m.display_name, "kind": m.info["kind"], "pred": 1, "label": "positive",
                "prob_pos": None if svm else 0.8, "score": 1.5, "score_kind": "margin" if svm else "log_odds",
                "n_tokens": None if svm else 300, "n_words": 7,
                "truncation_note": "" if svm else "This review has 300 tokens; the model reads the first 64.",
                "latency_ms": 12.0}

    def fake_explain(m, text, max_words=None):
        return [(seg, 1.0 if kind == "word" else None) for seg, kind in da.segment_text(text)]

    monkeypatch.setattr(da, "predict_any", fake_predict)
    monkeypatch.setattr(da, "explain_any", fake_explain)
    return ms


def test_predict_label_dict(models):
    label, details, hl = da.predict_handler(models, "BERT-base", TEXT)
    assert set(label) == {"Positive", "Negative"} and abs(sum(label.values()) - 1) < 1e-9
    assert hl == [] and "300 tokens" in details and "reads the first 64" in details and "12 ms" in details


def test_predict_svm_plain_string(models):
    label, details, hl = da.predict_handler(models, "TF-IDF + Linear SVM", TEXT)
    assert isinstance(label, str) and label == "Positive" and hl == []
    assert "not a probability" in details and "7 words" in details


@pytest.mark.parametrize("fn", ["predict", "explain"])
@pytest.mark.parametrize("bad", ["", "   ", "x" * 10_001])
def test_invalid_input_raises_gr_error(models, fn, bad):
    handler = da.predict_handler if fn == "predict" else da.explain_handler
    with pytest.raises(gr.Error):
        handler(models, "BERT-base", bad)


def test_unloaded_model_raises(models):
    with pytest.raises(gr.Error):
        da.predict_handler(models, "DistilBERT", TEXT)


def test_explain_over_limit(models):
    out, msg = da.explain_handler(models, "BERT-base", "one two three four five six seven eight")
    assert out == [] and "limited to 5 words" in msg and "8 words" in msg and "TF-IDF" in msg
    out, msg = da.explain_handler(models, "TF-IDF + Linear SVM", "one two three four five six seven eight")
    assert out and "Stop words" in msg


def test_explain_roundtrip(models):
    models["bert"].info["explain_max_words"] = 50
    out, msg = da.explain_handler(models, "BERT-base", TEXT)
    assert out and "".join(seg for seg, _ in out) == TEXT and "Stop words" not in msg
    out, msg = da.explain_handler(models, "TF-IDF + Linear SVM", TEXT)
    assert "".join(seg for seg, _ in out) == TEXT and "Stop words" in msg


def test_score_to_label_thresholds():
    f = da.score_to_label
    assert [f(x) for x in (1.0, 0.5, 0.4999, 0.15, 0.1499, 0.0, -0.1499, -0.15, -0.4999, -0.5, -1.0, None)] == [
        "strong +", "strong +", "+", "+", None, None, None, "−", "−", "strong −", "strong −", None]
    assert set(da.HIGHLIGHT_COLOR_MAP) == {"strong +", "+", "−", "strong −"}


def test_explain_labels(models):
    out, _ = da.explain_handler(models, "BERT-base", "great film")
    assert [lab for _, lab in out] == ["strong +", None, "strong +"]


def test_compare_handler(models, monkeypatch):
    frame = pd.DataFrame({"Model": ["BERT-base", "X"], "Prediction": ["Positive", "Negative"]})
    monkeypatch.setattr(da, "compare_all", lambda ms, text: frame)
    monkeypatch.setattr(da, "agreement_sentence", lambda df: "sentence")
    df, s = da.compare_handler(models, TEXT)
    assert df is frame and s == "sentence"

    def boom(ms, text):
        raise ValueError("Please enter a review.")

    monkeypatch.setattr(da, "compare_all", boom)
    with pytest.raises(gr.Error, match="Please enter a review"):
        da.compare_handler(models, "")


def test_resolve_hub_user(tmp_path, monkeypatch):
    monkeypatch.delenv("DEMO_HF_USER", raising=False)
    assert da.resolve_hub_user(None, tmp_path) is None
    (tmp_path / "space_settings.json").write_text(json.dumps({"hub_user": "from_file"}), encoding="utf-8")
    assert da.resolve_hub_user(None, tmp_path) == "from_file"
    monkeypatch.setenv("DEMO_HF_USER", "from_env")
    assert da.resolve_hub_user(None, tmp_path) == "from_env"
    assert da.resolve_hub_user("from_cli", tmp_path) == "from_cli"


def test_load_models_missing(monkeypatch):
    calls = []

    def fake_load(key, hub_user=None):
        if key in ("svm", "nb"):
            raise FileNotFoundError(key)
        calls.append(key)
        return _stub(key, "classical" if key in ("svm", "lr", "nb") else "transformer")

    monkeypatch.setattr(da, "load_any", fake_load)
    monkeypatch.setattr(da, "predict_any", lambda m, t: {})
    loaded = da.load_models(list(DEMO_ALL_KEYS), None)
    assert list(loaded) == ["bert", "distilbert", "lr"]

    def no_bert(key, hub_user=None):
        raise FileNotFoundError(key)

    monkeypatch.setattr(da, "load_any", no_bert)
    with pytest.raises(FileNotFoundError):
        da.load_models(list(DEMO_ALL_KEYS), None)


def test_about_and_header(models):
    md = da.about_markdown(models)
    assert "BERT-base" in md and "0.9000 (0.8900-0.9100)" in md and "first 64 and the last 190" in md
    assert "Sarcasm" in md and "Known weak spots" in md
    assert "90.0% accuracy" in da.header_markdown(models)


def test_examples_json():
    ex = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    assert len(ex) == 6
    need = {"id", "title", "text", "expected_label", "expect_correct", "note", "source", "predictions_at_build"}
    assert all(need <= set(e) for e in ex)
    assert sum(not e["expect_correct"] for e in ex) == 1
    assert all(set(e["predictions_at_build"]) == set(DEMO_ALL_KEYS) for e in ex)


def test_import_app_loads_no_model(monkeypatch):
    import src.demo_registry as reg

    def boom(*a, **k):
        raise AssertionError("a model was loaded at import time")

    for mod in (reg, da):
        monkeypatch.setattr(mod, "load_any", boom)
    spec = importlib.util.spec_from_file_location("demo_app_entry", APP_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.main) and callable(mod.build_ui)


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


@pytest.mark.slow
@pytest.mark.skipif(not (DEMO_MODELS_DIR / "bert" / "demo_config.json").exists(), reason="models/demo missing")
def test_live_app():
    import urllib.request

    from gradio_client import Client

    port = 7861
    py = os.environ.get("DEMO_TEST_PYTHON") or sys.executable
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "GRADIO_ANALYTICS_ENABLED": "False"}
    log = open(ROOT / "data" / "logs" / "live_app_test.log", "w", encoding="utf-8")  # noqa: SIM115
    proc = subprocess.Popen([py, str(APP_PY), "--port", str(port)], cwd=ROOT, env=env, stdout=log, stderr=log)
    try:
        deadline = time.time() + 180
        while time.time() < deadline:
            assert proc.poll() is None, "app exited early; see data/logs/live_app_test.log"
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3)
                break
            except OSError:
                time.sleep(2)
        else:
            pytest.fail("app did not start in 180 s")
        ex = json.loads(EXAMPLES.read_text(encoding="utf-8"))
        client = Client(f"http://127.0.0.1:{port}/", verbose=False)
        for e in ex[:2]:
            for name, key in (("BERT-base", "bert"), ("TF-IDF + Linear SVM", "svm")):
                label, _details, _ = client.predict(name, e["text"], api_name="/predict")
                shown = label["label"] if isinstance(label, dict) else label
                assert shown.lower() == e["predictions_at_build"][key] == e["expected_label"], (e["id"], key, label)
        for name in ("BERT-base", "TF-IDF + Logistic Regression"):
            hl, _msg = client.predict(name, ex[0]["text"], api_name="/explain")
            parts = hl["value"] if isinstance(hl, dict) else hl
            assert parts and "".join(p[0] if isinstance(p, (list, tuple)) else p["token"] for p in parts) == ex[0]["text"]
        table, sentence = client.predict(ex[2]["text"], api_name="/compare")
        rows = table["data"]
        assert len(rows) == 5 and sentence
        got = {MODEL_DISPLAY_NAMES[k]: ex[2]["predictions_at_build"][k].capitalize() for k in DEMO_ALL_KEYS}
        assert {r[0]: r[2] for r in rows} == got
    finally:
        client = None
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
        proc.wait(timeout=30)
        log.close()
    time.sleep(1)
    assert _port_free(port)
