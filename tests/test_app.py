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
import test_preprocess_steps as tps

import src.demo_app as da
import src.preprocess_steps as ps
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


# ----------------------------------------------------------------------------- preprocessing walkthrough (5C2)
CLASSICAL_NAME, BERT_NAME = da.PIPELINE_NAMES


@pytest.fixture()
def walk_models(monkeypatch):
    monkeypatch.setattr(ps, "predict_any", lambda m, t: {"prob_pos": 0.9, "pred": 1, "label": "positive",
                                                          "n_tokens": 12, "truncation_note": ""})
    bert = SimpleNamespace(key="bert", tokenizer=tps.FakeTok(), max_len=256, strategy="head_tail")
    return {"lr": SimpleNamespace(key="lr", pipeline=tps._tiny_pipeline()), "bert": bert}


def test_step_click_returns_step_and_unlocks_next(walk_models):
    n = len(ps.STEP_TITLES["classical"])
    panels, unlocked = da.walkthrough_step(walk_models, CLASSICAL_NAME, da.DEFAULT_REVIEW, 1, 1)
    assert [p["number"] for p in panels] == [1] and panels[0]["title"] == "Raw review" and unlocked == 2
    assert da.button_flags(CLASSICAL_NAME, unlocked) == [True, True] + [False] * (n - 2)
    panels, unlocked = da.walkthrough_step(walk_models, CLASSICAL_NAME, da.DEFAULT_REVIEW, 4, unlocked + 2)
    assert panels[0]["number"] == 4 and panels[0]["key"] == "lowercase" and unlocked == 5
    panels, unlocked2 = da.walkthrough_step(walk_models, CLASSICAL_NAME, da.DEFAULT_REVIEW, 2, unlocked)
    assert panels[0]["key"] == "html" and unlocked2 == unlocked  # clicking an earlier step never locks buttons
    panels, unlocked = da.walkthrough_step(walk_models, CLASSICAL_NAME, da.DEFAULT_REVIEW, n, n)
    assert unlocked == n and panels[0]["summary"].startswith("sum of contributions")
    for bad in (0, n + 1):
        with pytest.raises(gr.Error):
            da.walkthrough_step(walk_models, CLASSICAL_NAME, da.DEFAULT_REVIEW, bad, 1)


def test_reset_and_labels():
    panels, unlocked = da.walkthrough_reset()
    assert panels == [] and unlocked == 1
    for name in da.PIPELINE_NAMES:
        flags = da.button_flags(name, unlocked)
        assert flags[0] and not any(flags[1:])
        labels = da.step_button_labels(name)
        assert labels[0] == "1. Raw review" and len(labels) == len(flags)
    assert da.step_button_labels(BERT_NAME)[3] == "4. Truncation"


def test_show_all_returns_every_step(walk_models):
    for name, key in ((CLASSICAL_NAME, "classical"), (BERT_NAME, "bert")):
        panels, unlocked = da.walkthrough_all(walk_models, name, da.DEFAULT_REVIEW)
        assert [p["title"] for p in panels] == ps.STEP_TITLES[key] and unlocked == len(panels)
        assert all(p["summary"] for p in panels)


def test_bert_pipeline_handler_without_real_model(walk_models):
    long_text = " ".join(f"w{i}" for i in range(600))
    panels, unlocked = da.walkthrough_step(walk_models, BERT_NAME, long_text, 4, 1)
    p = panels[0]
    assert p["key"] == "truncation" and unlocked == 5 and "first 64 + last 190" in p["summary"]
    assert {lab for _, lab in p["display"] if lab} == {"kept", "dropped (truncation)"} and "dropped" in p["legend"]
    panels, _ = da.walkthrough_step(walk_models, BERT_NAME, da.DEFAULT_REVIEW, 7, 7)
    assert panels[0]["summary"] == "P(positive) = 0.900 → positive"
    panels, _ = da.walkthrough_step(walk_models, BERT_NAME, da.DEFAULT_REVIEW, 6, 6)
    assert len(panels[0]["table"]) <= ps.TABLE_ROWS_POSITIONS and panels[0]["table_note"]


def test_walkthrough_invalid_input_and_missing_model(walk_models):
    with pytest.raises(gr.Error):
        da.walkthrough_step(walk_models, CLASSICAL_NAME, "  ", 1, 1)
    with pytest.raises(gr.Error):
        da.walkthrough_all(walk_models, CLASSICAL_NAME, "x" * 10_001)
    with pytest.raises(gr.Error):
        da.walkthrough_step({}, BERT_NAME, da.DEFAULT_REVIEW, 1, 1)
    with pytest.raises(gr.Error):
        da.walkthrough_step(walk_models, "nope", da.DEFAULT_REVIEW, 1, 1)


def test_preprocess_api_payloads_are_json(walk_models):
    one = da.preprocess_step_api(walk_models, CLASSICAL_NAME, da.DEFAULT_REVIEW, 10)
    assert one["step"] == 10 and one["table"] and one["display"]
    allp = da.preprocess_all_api(walk_models, BERT_NAME, da.DEFAULT_REVIEW)
    assert [s["step"] for s in allp["steps"]] == list(range(1, 8))
    json.dumps([one, allp])


def test_legend_matches_color_map():
    disp = [("a", "removed"), ("b", None), ("c", "kept negation")]
    md = da.legend_markdown(disp)
    assert ps.STEP_COLOR_MAP["removed"] in md and ps.STEP_COLOR_MAP["kept negation"] in md and "added" not in md
    assert da.legend_markdown([("a", None)]) == ""
    assert {lab for lab in ps.LABEL_HELP} == set(ps.STEP_COLOR_MAP) == set(da.WALK_COLOR_MAP)


def test_dataset_prep_markdown_reads_files(tmp_path):
    md = da.dataset_prep_markdown()
    m = json.loads((ROOT / "results" / "data_split_manifest.json").read_text(encoding="utf-8"))
    for n in (m["rows"]["train"], m["rows"]["val"], m["rows"]["test"], m["dedupe"]["train_duplicate_rows_dropped"]):
        assert f"{n:,}" in md
    assert "50,000" in md and "only once" in md
    assert "not available" in da.dataset_prep_markdown(tmp_path / "missing.json")
    assert "kept for one final evaluation" in da.dataset_prep_markdown(ROOT / "results" / "data_split_manifest.json",
                                                                        tmp_path / "none.json")


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


@pytest.mark.slow
@pytest.mark.skipif(not (DEMO_MODELS_DIR / "bert" / "demo_config.json").exists(), reason="models/demo missing")
def test_live_app():
    import urllib.request

    from gradio_client import Client

    port = int(os.environ.get("DEMO_TEST_PORT", "7861"))
    py = os.environ.get("DEMO_TEST_PYTHON") or sys.executable
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "GRADIO_ANALYTICS_ENABLED": "False"}
    (ROOT / "data" / "logs").mkdir(parents=True, exist_ok=True)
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
        lr_label, _d, _h = client.predict("TF-IDF + Logistic Regression", da.DEFAULT_REVIEW, api_name="/predict")
        lr_label = lr_label["label"] if isinstance(lr_label, dict) else lr_label
        for name, key in zip(da.PIPELINE_NAMES, ("classical", "bert"), strict=True):
            n = len(ps.STEP_TITLES[key])
            for k in range(1, n + 1):
                r = client.predict(name, da.DEFAULT_REVIEW, k, api_name="/preprocess_step")
                assert r["step"] == k and r["title"] == ps.STEP_TITLES[key][k - 1] and r["summary"] and r["explanation"]
                assert r["display"] or r["table"]
                if key == "classical" and k == n:
                    assert r["summary"].endswith(lr_label.lower())
            everything = client.predict(name, da.DEFAULT_REVIEW, api_name="/preprocess_all")
            assert [s["title"] for s in everything["steps"]] == ps.STEP_TITLES[key]
            assert all(s["summary"] and (s["display"] or s["table"]) for s in everything["steps"])
    finally:
        client = None
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
        proc.wait(timeout=30)
        log.close()
    time.sleep(1)
    assert _port_free(port)
