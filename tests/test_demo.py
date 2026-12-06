"""Phase 5A demo: segmentation, log-odds highlights, source resolution, export, import audit."""

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import src.demo_model as dmod
import src.explain as ex
import src.export_demo as ed
from src.config import DEMO_MAX_CHARS, DEMO_MODELS_DIR, HF_REPO_NAMES, ROOT
from src.demo_model import (
    resolve_model_source,
    truncation_note,
    validate_text,
)
from src.explain import normalise_for_display, occlusion_highlights, segment_text


# ------------------------------------------------------------------ segment_text
@pytest.mark.parametrize(
    "text, n_words",
    [("Not bad... at ALL!!", 4), ("don't", 1), ("It’s great", 2), ("line1\nline2", 2), ("", 0)],
)
def test_segment_text_round_trip_and_word_count(text, n_words):
    segs = segment_text(text)
    assert "".join(s for s, _ in segs) == text
    assert sum(k == "word" for _, k in segs) == n_words


def test_segment_text_kinds_and_apostrophes():
    assert segment_text("don't stop!") == [("don't", "word"), (" ", "space"), ("stop", "word"), ("!", "punct")]
    assert [s for s, k in segment_text("It’s great") if k == "word"] == ["It’s", "great"]


# ------------------------------------------------------------------ occlusion_highlights
def _stub(monkeypatch, fixed=None):
    def fake(model, tok, texts, max_len, strategy, batch_size, device, fp16):
        p = np.array([min(0.1 + 0.3 * t.split().count("good"), 0.9) for t in texts])
        if fixed is not None:
            p = np.array([fixed(t) for t in texts], dtype=float)
        return (p >= 0.5).astype(int), p, np.zeros(len(texts), dtype=int)

    monkeypatch.setattr(ex, "predict_transformer", fake)


def test_highlights_scores_and_round_trip(monkeypatch):
    _stub(monkeypatch)
    text = "A good film, really good!"
    out = occlusion_highlights(text, None, None, 256, "head", "cpu", max_words=10)
    assert "".join(s for s, _ in out) == text
    kinds = {}
    for (seg, score), (_, kind) in zip(out, segment_text(text), strict=True):
        if kind != "word":
            assert score is None
        kinds.setdefault(seg, score)
    assert kinds["good"] > 0 and kinds["A"] == pytest.approx(0.0)
    assert kinds[" "] is None and kinds[","] is None and kinds["!"] is None


def test_highlights_too_many_or_zero_words_raise(monkeypatch):
    _stub(monkeypatch)
    with pytest.raises(ValueError):
        occlusion_highlights("one two three", None, None, 256, "head", "cpu", max_words=2)
    with pytest.raises(ValueError):
        occlusion_highlights("... !!!", None, None, 256, "head", "cpu", max_words=5)


def test_highlights_clip_probability_one(monkeypatch):
    _stub(monkeypatch, fixed=lambda t: 1.0 if "good" in t.split() else 0.0)
    out = occlusion_highlights("so good", None, None, 256, "head", "cpu", max_words=5)
    scores = [s for _, s in out if s is not None]
    assert all(math.isfinite(s) for s in scores)
    assert dict(out)["good"] == pytest.approx(2 * math.log(1e6 - 1), rel=1e-6)


def test_normalise_for_display():
    out = normalise_for_display([("a", 2.0), (" ", None), ("b", -4.0), ("c", 1.0004)])
    vals = [s for _, s in out if s is not None]
    assert max(abs(v) for v in vals) == 1.0 and out[1][1] is None and out[0][1] == 0.5
    zero = normalise_for_display([("a", 0.0), (" ", None), ("b", 0.0)])
    assert [s for _, s in zero] == [0.0, None, 0.0]


# ------------------------------------------------------------------ demo_model helpers
def test_resolve_model_source(tmp_path):
    (tmp_path / "bert").mkdir()
    (tmp_path / "bert" / "demo_config.json").write_text("{}", encoding="utf-8")
    assert resolve_model_source("bert", tmp_path) == str(tmp_path / "bert")
    assert resolve_model_source("distilbert", tmp_path, hub_user="me") == f"me/{HF_REPO_NAMES['distilbert']}"
    with pytest.raises(FileNotFoundError, match="demo_config.json"):
        resolve_model_source("distilbert", tmp_path)


def test_validate_text():
    assert validate_text("  fine  ") == "fine"
    with pytest.raises(ValueError, match="Please enter a review"):
        validate_text("   ")
    with pytest.raises(ValueError, match="DEMO_MAX_CHARS"):
        validate_text("x" * (DEMO_MAX_CHARS + 1))


def test_truncation_note():
    note = truncation_note(812, 256, "head_tail")
    assert "812" in note and "first 64" in note and "last 190" in note
    assert truncation_note(200, 256, "head_tail") == "" and truncation_note(256, 256, "head_tail") == ""
    assert "first 254" in truncation_note(300, 256, "head")


def test_classical_stop_words_still_importable():
    from src.data import CLASSICAL_STOP_WORDS, NEGATIONS, _classical_stop_words

    assert CLASSICAL_STOP_WORDS == _classical_stop_words() and "not" not in CLASSICAL_STOP_WORDS
    assert not (CLASSICAL_STOP_WORDS & NEGATIONS)


# ------------------------------------------------------------------ export
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def _fake_world(tmp_path, monkeypatch, id2label=None, fingerprint="match"):
    src = tmp_path / "orig"
    src.mkdir()
    labels = id2label or {"0": "negative", "1": "positive"}
    cfg = {"model_type": "bert", "id2label": labels, "label2id": {v: int(k) for k, v in labels.items()},
           "hidden_size": 4}
    (src / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (src / "model.safetensors").write_bytes(b"weights" * 100)
    (src / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src / "training_args.bin").write_bytes(b"pickle")
    sha = ed.sha256_file(src / "model.safetensors")
    runs = tmp_path / "runs" / "run1"
    runs.mkdir(parents=True)
    (runs / "config.json").write_text(json.dumps({"max_len": 256, "strategy": "head_tail"}), encoding="utf-8")
    results = tmp_path / "results"
    results.mkdir()
    cols = ["accuracy", "accuracy_ci_low", "accuracy_ci_high", "precision", "recall", "f1", "f1_ci_low",
            "f1_ci_high", "roc_auc", "val_accuracy", "val_f1"]
    (results / "test_metrics.csv").write_text(
        "model," + ",".join(cols) + "\nbert," + ",".join("0.9" for _ in cols) + "\n", encoding="utf-8")
    (results / "efficiency.csv").write_text("model,cpu_ms_per_1k,model_size_mb\nbert,100.0,1.5\n", encoding="utf-8")
    fps = {"bert": {"models/bert/run1/model.safetensors": sha if fingerprint == "match" else "0" * 64}}
    if fingerprint == "missing":
        fps = {"bert": {"models/bert/run1/other.safetensors": sha}}
    marker = results / "TEST_EVAL_DONE.json"
    marker.write_text(json.dumps({"model_fingerprints": fps}), encoding="utf-8")
    monkeypatch.setattr(ed, "_resolve_run", lambda k: {"run_id": "run1", "model_dir": src, "max_len": 256,
                                                      "strategy": "head_tail"})
    monkeypatch.setattr(ed, "DEMO_MODELS_DIR", tmp_path / "demo")
    monkeypatch.setattr(ed, "BERT_RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(ed, "TEST_RESULTS_DIR", results)
    monkeypatch.setattr(ed, "TEST_DONE_MARKER", marker)
    return src, sha


def test_export_copies_bytes_and_keeps_matching_config(tmp_path, monkeypatch):
    src, sha = _fake_world(tmp_path, monkeypatch)
    out = ed.export_demo_model("bert")
    assert (out / "config.json").read_bytes() == (src / "config.json").read_bytes()
    assert (out / "tokenizer.json").read_bytes() == (src / "tokenizer.json").read_bytes()
    assert not (out / "training_args.bin").exists()
    cfg = json.loads((out / "demo_config.json").read_text(encoding="utf-8"))
    assert cfg["weights_sha256"] == {"model.safetensors": sha} and SHA_RE.match(sha)
    assert cfg["omitted_files"] == ["training_args.bin"] and cfg["explain_max_words"] is None
    assert cfg["max_len"] == 256 and cfg["test"]["f1"] == 0.9 and cfg["val"] == {"accuracy": 0.9, "f1": 0.9}
    assert cfg["cpu_ms_per_1k_phase4"] == 100.0 and cfg["model_size_mb"] == 1.5
    with pytest.raises(FileExistsError):
        ed.export_demo_model("bert")
    assert ed.export_demo_model("bert", force=True) == out


def test_export_rewrites_labels_in_copy_only(tmp_path, monkeypatch):
    src, sha = _fake_world(tmp_path, monkeypatch, id2label={"0": "LABEL_0", "1": "LABEL_1"})
    before = (src / "config.json").read_bytes()
    out = ed.export_demo_model("bert")
    copy = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert copy["id2label"] == {"0": "negative", "1": "positive"}
    assert copy["label2id"] == {"negative": 0, "positive": 1} and copy["hidden_size"] == 4
    assert (src / "config.json").read_bytes() == before  # original untouched
    assert ed.sha256_file(out / "model.safetensors") == sha


def test_export_fingerprint_mismatch_and_not_found(tmp_path, monkeypatch):
    _fake_world(tmp_path, monkeypatch, fingerprint="mismatch")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        ed.export_demo_model("bert")
    assert not (tmp_path / "demo" / "bert").exists()


def test_export_fingerprint_not_found(tmp_path, monkeypatch):
    _fake_world(tmp_path, monkeypatch, fingerprint="missing")
    with pytest.raises(RuntimeError, match="fingerprint not found"):
        ed.export_demo_model("bert")
    assert not (tmp_path / "demo" / "bert").exists()


# ------------------------------------------------------------------ guards
def test_import_audit_subprocess():
    code = ("import sys, src.demo_model, src.explain; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & "
            "{'datasets','sklearn','matplotlib','seaborn','jupytext'}))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         encoding="utf-8", check=True)
    assert out.stdout.strip() == "[]"


def test_phase5_sources_never_load_the_test_split():
    for name in ("export_demo.py", "demo_model.py"):
        src = (ROOT / "src" / name).read_text(encoding="utf-8")
        for call in re.findall(r"load_splits\(([^)]*)\)", src):
            assert "test" not in call, f"{name}: load_splits({call})"


# ------------------------------------------------------------------ slow: the real export
@pytest.mark.slow
@pytest.mark.skipif(not (DEMO_MODELS_DIR / "bert").exists(), reason="models/demo/bert not exported")
def test_real_demo_model_predicts_positive():
    dm = dmod.load_demo_model("bert", DEMO_MODELS_DIR / "bert")
    res = dmod.predict_one(dm, "The movie was good.")
    assert res["pred"] == 1 and res["label"] == "positive" and res["prob_pos"] > 0.9
    assert isinstance(Path(DEMO_MODELS_DIR), Path)
