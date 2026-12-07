"""Phase 5C2: the step chains equal the real pipelines (validation only; the test split is never loaded)."""

from __future__ import annotations

import joblib
import numpy as np
import pytest

import src.preprocess_steps as ps
from src.bert_data import encode_texts, truncate_ids
from src.config import DEMO_MODELS_DIR, SEED
from src.data import clean_classical, clean_light, load_splits, make_debug_subset

CRAFTED = "I didn't like it.<br /><br />The ACTING wasn't GREAT, but we can't say it's awful!!! 9/10 — the film's end."


def _tiny_pipeline():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    docs = ["great film good acting", "bad film awful acting not good", "great ending not bad", "awful boring bad plot",
            "good great watch", "boring awful not worth"] * 2
    y = [1, 0, 1, 0, 1, 0] * 2
    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=False)),
                     ("clf", LogisticRegression(random_state=SEED))])
    return pipe.fit(docs, y)


class FakeTok:
    """Whitespace tokenizer with the few members `bert_steps` and `encode_texts` use."""

    cls_token_id, sep_token_id = 1, 2
    model_input_names = ("input_ids", "attention_mask")

    def __init__(self):
        self.vocab = {}

    def _id(self, w):
        return self.vocab.setdefault(w, 10 + len(self.vocab))

    def __call__(self, texts, add_special_tokens=False, truncation=False):
        return {"input_ids": [[self._id(w) for w in t.lower().split()] for t in texts]}

    def convert_ids_to_tokens(self, ids):
        inv = {v: k for k, v in self.vocab.items()} | {1: "[CLS]", 2: "[SEP]"}
        return [inv[i] for i in ids]

    def num_special_tokens_to_add(self, pair=False):
        return 2


def _stub_predict(monkeypatch):
    monkeypatch.setattr(ps, "predict_any", lambda m, t: {"prob_pos": 0.9, "pred": 1, "label": "positive",
                                                          "n_tokens": 5, "truncation_note": ""})


# ----------------------------------------------------------------------------- fast synthetic tests
def test_classical_crafted_marks():
    steps = ps.classical_steps(CRAFTED, _tiny_pipeline())
    assert [s.key for s in steps] == [k for k, _ in ps._KEYS[ps.CLASSICAL]]
    assert [s.title for s in steps] == ps.STEP_TITLES[ps.CLASSICAL]
    by = {s.key: s for s in steps}
    assert "<br" not in by["html"].output and "<br" in by["raw"].output
    assert ("<br /><br />", "removed") in by["html"].display
    assert by["whitespace"].output == clean_light(CRAFTED)
    assert by["lowercase"].output == clean_light(CRAFTED).lower() and by["lowercase"].output.count("ACTING") == 0
    assert "will not" not in by["contractions"].output and "did not like" in by["contractions"].output
    assert "cannot" in by["contractions"].output and "wasn't" not in by["contractions"].output
    letters = by["letters"]
    assert all(c.isalpha() or c == " " for c in letters.output)
    assert any(lab == "removed" and "9" in seg for seg, lab in letters.display)
    words = by["words"].output
    assert words == letters.output.split()
    stop = dict(by["stopwords"].display)
    assert stop["not"] == "kept negation" and stop["the"] == "removed" and stop["film"] == "kept"
    assert by["stopwords"].stats["negations_kept"] == 3  # not, not, cannot
    assert by["stopwords"].output.count("not") == 2 and "cannot" in by["stopwords"].output
    frag = [seg for seg, lab in by["fragments"].display if lab == "removed"]
    assert "s" in frag and "d" not in by["fragments"].output
    assert " ".join(by["fragments"].output) == clean_classical(CRAFTED)
    assert by["tfidf"].output.nnz > 0 and len(by["tfidf"].table) <= ps.TABLE_ROWS_FEATURES
    assert by["model"].stats["label"] in ("positive", "negative") and by["model"].table is not None


def test_classical_upto_and_validation():
    pipe = _tiny_pipeline()
    assert [s.key for s in ps.classical_steps(CRAFTED, pipe, upto=3)] == ["raw", "html", "whitespace"]
    with pytest.raises(ValueError):
        ps.classical_steps("   ", pipe)
    with pytest.raises(ValueError):
        ps.classical_steps("x" * 10_001, pipe)
    assert ps.classical_steps("x" * 10_001, pipe, upto=1, validate=False)


def test_bert_short_no_truncation(monkeypatch):
    _stub_predict(monkeypatch)
    tok = FakeTok()
    steps = ps.bert_steps("A fine film.<br />Not bad", tok, object(), 256, "head_tail")
    by = {s.key: s for s in steps}
    assert [s.title for s in steps] == ps.STEP_TITLES[ps.BERT]
    assert by["truncation"].stats["tokens_dropped"] == 0 and "nothing is dropped" in by["truncation"].explanation
    assert all(lab != "dropped (truncation)" for _, lab in by["truncation"].display)
    assert by["special"].output[0] == 1 and by["special"].output[-1] == 2
    assert by["ids"].output["attention_mask"] == [1] * len(by["ids"].output["input_ids"])
    assert by["output"].stats["label"] == "positive"


def test_bert_long_text_keeps_64_plus_190(monkeypatch):
    _stub_predict(monkeypatch)
    tok = FakeTok()
    text = " ".join(f"w{i}" for i in range(600))
    steps = ps.bert_steps(text, tok, object(), 256, "head_tail", upto=6)
    t = steps[3]
    assert t.stats["tokens_before"] == 600 and t.stats["head_kept"] == 64 and t.stats["tail_kept"] == 190
    assert t.stats["tokens_kept"] == 254 and t.stats["tokens_dropped"] == 346
    labels = [lab for seg, lab in t.display if seg.strip()]
    assert labels.count("kept") == 254 and labels.count("dropped (truncation)") == 346
    assert labels[:64] == ["kept"] * 64 and labels[-190:] == ["kept"] * 190
    assert len(steps[5].output["input_ids"]) == 256 and len(steps[5].table) == ps.TABLE_ROWS_POSITIONS
    head = ps.bert_steps(text, tok, object(), 256, "head", upto=4)[3]
    assert head.stats["head_kept"] == 254 and head.stats["tail_kept"] == 0


# ----------------------------------------------------------------------------- slow equality tests
needs_models = pytest.mark.skipif(not (DEMO_MODELS_DIR / "lr" / "model.joblib").exists(), reason="models/demo missing")


@pytest.mark.slow
@needs_models
def test_classical_chain_equals_real_pipeline_on_all_validation():
    val = load_splits(("val",))["val"]
    assert len(val) == 2491
    pipe = joblib.load(DEMO_MODELS_DIR / "lr" / "model.joblib")
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    for text in val["text"]:
        steps = ps.classical_steps(text, pipe, validate=False)
        by = {s.key: s for s in steps}
        assert by["whitespace"].output == clean_light(text)
        cleaned = clean_classical(text)
        assert " ".join(by["fragments"].output) == cleaned
        ref = vec.transform([cleaned]).tocsr()
        got = by["tfidf"].output
        assert np.array_equal(got.indices, ref.indices) and np.array_equal(got.data, ref.data)
        assert abs(by["model"].stats["prob_pos"] - float(pipe.predict_proba([cleaned])[0, 1])) < 1e-12
        assert by["model"].stats["pred"] == int(pipe.predict([cleaned])[0])
        assert abs(by["model"].stats["log_odds"] - float(clf.decision_function(ref)[0])) < 1e-9


@pytest.mark.slow
@needs_models
def test_bert_chain_equals_encode_texts_on_200_validation():
    from transformers import AutoTokenizer

    folder = DEMO_MODELS_DIR / "bert"
    tok = AutoTokenizer.from_pretrained(str(folder), use_fast=True)
    import json

    info = json.loads((folder / "demo_config.json").read_text(encoding="utf-8"))
    max_len, strategy = int(info["max_len"]), info["strategy"]
    val = load_splits(("val",))["val"]
    sub = make_debug_subset(val, 200, seed=SEED)
    n_trunc = 0
    for text in sub["text"]:
        steps = ps.bert_steps(text, tok, object(), max_len, strategy, upto=6, validate=False)
        by = {s.key: s for s in steps}
        ref = encode_texts([clean_light(text)], tok, max_len, strategy)
        out = by["ids"].output
        assert out["input_ids"] == ref["input_ids"][0] and out["attention_mask"] == ref["attention_mask"][0]
        ids = by["wordpiece"].output
        kept = truncate_ids(list(ids), max_len, strategy)
        t = by["truncation"].stats
        assert t["tokens_kept"] == len(kept) and t["tokens_dropped"] == len(ids) - len(kept)
        assert by["truncation"].output == kept
        n_trunc += t["tokens_dropped"] > 0
        if t["tokens_dropped"]:
            assert (t["head_kept"], t["tail_kept"]) == ((max_len // 4), max_len - 2 - max_len // 4) or strategy == "head"
    assert n_trunc > 0  # the sample contains truncated reviews, so that branch is exercised


@pytest.mark.slow
@needs_models
def test_bert_model_output_equals_predict_one_and_forward_on_ids():
    import json

    import torch

    from src.demo_model import load_demo_model, predict_one
    from src.demo_registry import predict_any

    dm = load_demo_model("bert", DEMO_MODELS_DIR / "bert", "cpu")
    assert json.loads((DEMO_MODELS_DIR / "bert" / "demo_config.json").read_text(encoding="utf-8"))["max_len"]
    val = load_splits(("val",))["val"]
    for text in make_debug_subset(val, 6, seed=SEED)["text"]:
        text = text[:9000]
        steps = ps.bert_steps(text, dm.tokenizer, dm, dm.max_len, dm.strategy)
        out = steps[-1].stats
        ref = predict_one(dm, text)
        assert out["prob_pos"] == ref["prob_pos"] and out["pred"] == ref["pred"]
        assert out["prob_pos"] == predict_any(dm, text)["prob_pos"]
        ids = steps[5].output
        with torch.no_grad():
            logits = dm.model(input_ids=torch.tensor([ids["input_ids"]]),
                              attention_mask=torch.tensor([ids["attention_mask"]])).logits
        assert abs(float(torch.softmax(logits.float(), -1)[0, 1]) - ref["prob_pos"]) < 1e-5
