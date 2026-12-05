"""Inference module tests: order preservation, baseline wrapper, fingerprints (no downloads)."""

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import clean_classical
from src.inference import (
    predict_baseline,
    predict_transformer,
    resolve_run,
    sha256_file,
)

TEXTS = [
    "Great film.",
    "Terrible! " * 400,  # far longer than max_len -> truncated
    "I did not like it at all, but the ending was fine.",
    "ok",
    "A long and rambling review that says very little. " * 30,
    "Loved it <br /> every minute of it.",
    "Not good. Not bad. Not anything much really.",
]


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification

    try:
        tok = AutoTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
    except Exception:  # noqa: BLE001 - any failure to load means not cached
        pytest.skip("bert-base-uncased tokenizer not cached")
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=32, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=64, num_labels=2)  # fmt: skip
    return BertForSequenceClassification(cfg).eval(), tok


@pytest.mark.parametrize("strategy", ["head", "head_tail"])
def test_predict_transformer_keeps_input_order(tiny, strategy):
    model, tok = tiny
    pred, prob, ntok = predict_transformer(model, tok, TEXTS, 64, strategy, 3, "cpu", False)
    assert len(pred) == len(prob) == len(ntok) == len(TEXTS)
    for i, t in enumerate(TEXTS):
        p1, q1, n1 = predict_transformer(model, tok, [t], 64, strategy, 1, "cpu", False)
        assert p1[0] == pred[i]
        assert np.allclose(q1[0], prob[i], atol=1e-5)
        assert n1[0] == ntok[i]
    assert ntok[1] > 64 > ntok[3]  # n_tokens is the untruncated length
    assert set(np.unique(pred)) <= {0, 1}
    assert np.array_equal(pred, (prob >= 0.5).astype(int))


def test_predict_transformer_batch_size_invariant(tiny):
    model, tok = tiny
    a = predict_transformer(model, tok, TEXTS, 64, "head", 2, "cpu", False)
    b = predict_transformer(model, tok, TEXTS, 64, "head", 7, "cpu", False)
    assert np.allclose(a[1], b[1], atol=1e-5)
    assert np.array_equal(a[2], b[2])


def test_predict_transformer_empty(tiny):
    model, tok = tiny
    pred, prob, ntok = predict_transformer(model, tok, [], 64, "head", 4, "cpu", False)
    assert len(pred) == len(prob) == len(ntok) == 0


def test_predict_baseline_applies_clean_classical():
    raw = ["This movie was NOT good!!", "Great film, loved it.", "Awful. Boring <br /> plot.",
           "Wonderful acting and a lovely story."]  # fmt: skip
    y = [0, 1, 0, 1]
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LinearSVC(random_state=42))])
    pipe.fit([clean_classical(t) for t in raw], y)
    pred, score = predict_baseline(pipe, raw)
    assert list(pred) == list(pipe.predict([clean_classical(t) for t in raw]))
    assert np.allclose(score, pipe.decision_function([clean_classical(t) for t in raw]))


def test_sha256_file(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_resolve_run_rejects_unknown_key():
    with pytest.raises(ValueError):
        resolve_run("svm")
