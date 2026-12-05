"""Explanation helpers: top_words, select_examples, occlusion (stubbed model)."""

import numpy as np
import pandas as pd
import pytest

import src.explain as ex
from src.explain import occlusion_attributions, select_examples, top_words


def test_top_words_orders_by_absolute_value_and_keeps_sign():
    attr = [("a", 0.1), ("b", -0.5), ("c", 0.3), ("d", -0.3), ("e", 0.0)]
    top = top_words(attr, k=3)
    assert top == [("b", -0.5), ("c", 0.3), ("d", -0.3)]  # tie c/d keeps word order
    assert top_words(attr, k=10) == top_words(attr, k=99) and len(top_words(attr, k=10)) == 5


def _synthetic():
    ids = [f"test_{i:05d}" for i in range(12)]
    # (label, score): 2 TP at 0.99 (tie), TN, FP x3, FN x3, plus a long text that must be excluded
    spec = [(1, 0.99), (1, 0.99), (1, 0.6), (0, 0.01), (0, 0.4), (0, 0.97), (0, 0.9), (0, 0.8),
            (1, 0.05), (1, 0.2), (1, 0.3), (1, 0.999)]
    preds = pd.DataFrame({"review_id": ids, "label": [s[0] for s in spec], "score_bert": [s[1] for s in spec]})
    texts = pd.DataFrame({"review_id": ids, "text_clean": ["word " * 10] * 11 + ["word " * 400]})
    return preds, texts


def test_select_examples_types_ties_and_length_filter():
    preds, texts = _synthetic()
    out = select_examples(preds, texts, max_words=150)
    assert len(out) == 6
    assert list(out["example_type"]) == ["TP", "TN", "FP", "FP", "FN", "FN"]
    assert out.loc[0, "review_id"] == "test_00000"  # tie at 0.99 -> lower review_id
    assert "test_00011" not in set(out["review_id"])  # 400 words > 150, though its score is 0.999
    assert list(out.loc[out["example_type"] == "FP", "review_id"]) == ["test_00005", "test_00006"]
    assert list(out.loc[out["example_type"] == "FN", "review_id"]) == ["test_00008", "test_00009"]
    assert out.loc[1, "review_id"] == "test_00003"


def _stub(monkeypatch):
    def fake(model, tok, texts, max_len, strategy, batch_size, device, fp16):
        p = np.array([0.1 * len(t.split()) + (0.3 if "good" in t.split() else 0.0) for t in texts])
        return (p >= 0.5).astype(int), p, np.zeros(len(texts), dtype=int)

    monkeypatch.setattr(ex, "predict_transformer", fake)


def test_occlusion_sign_and_length(monkeypatch):
    _stub(monkeypatch)
    attr = occlusion_attributions("a good film", None, None, 256, "head", "cpu", False)
    assert [w for w, _ in attr] == ["a", "good", "film"]
    scores = dict(attr)
    assert scores["a"] == pytest.approx(0.1) and scores["film"] == pytest.approx(0.1)
    assert scores["good"] == pytest.approx(0.4) and all(s > 0 for s in scores.values())


def test_occlusion_errors(monkeypatch):
    _stub(monkeypatch)
    with pytest.raises(ValueError):
        occlusion_attributions("   ", None, None, 256, "head", "cpu", False)
    with pytest.raises(ValueError):
        occlusion_attributions(" ".join(["w"] * 301), None, None, 256, "head", "cpu", False)
    assert len(occlusion_attributions(" ".join(["w"] * 300), None, None, 256, "head", "cpu", False)) == 300
