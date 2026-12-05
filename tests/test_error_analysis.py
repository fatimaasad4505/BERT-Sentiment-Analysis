import numpy as np
import pandas as pd
import pytest

from src.error_analysis import (
    agreement_table,
    confidence_table,
    kept_text,
    sample_errors,
)


def _preds(n=200, seed=0):
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    score = np.clip(label * 0.8 + rng.normal(0.1, 0.3, n), 0.001, 0.999)
    return pd.DataFrame(
        {
            "review_id": [f"test_{i:05d}" for i in range(n)],
            "label": label,
            "n_tokens": rng.integers(20, 700, n),
            "pred_bert": (score >= 0.5).astype(int),
            "score_bert": score,
        }
    ).sample(frac=1, random_state=1)  # shuffled input order


def test_sample_errors_deterministic_counts_types():
    p = _preds()
    a = sample_errors(p, "bert", n_per_type=5, seed=42)
    b = sample_errors(p.sample(frac=1, random_state=7), "bert", n_per_type=5, seed=42)
    assert a.equals(b)  # independent of input row order
    assert list(a.columns) == ["review_id", "error_type", "label", "pred", "prob_pos", "n_tokens"]
    assert (a["error_type"] == "FP").sum() == 5 and (a["error_type"] == "FN").sum() == 5
    fp, fn = a[a["error_type"] == "FP"], a[a["error_type"] == "FN"]
    assert ((fp["label"] == 0) & (fp["pred"] == 1)).all()
    assert ((fn["label"] == 1) & (fn["pred"] == 0)).all()
    assert a["review_id"].is_unique
    assert not a.equals(sample_errors(p, "bert", n_per_type=5, seed=1))


def test_sample_errors_too_many_requested():
    with pytest.raises(ValueError):
        sample_errors(_preds(20), "bert", n_per_type=500)


def test_confidence_table_hand_made():
    label = [1, 1, 0, 0, 1, 0, 1]
    p = [0.55, 0.45, 0.05, 0.95, 1.0, 0.5, 0.0]
    # conf:  .55   .55   .95  .95  1.0  .5   1.0
    # right: yes   no    yes  no   yes  no*  no
    # *p=0.5 -> predicted positive, label 0 -> wrong
    t = confidence_table(label, p)
    assert list(t["n"]) == [3, 0, 0, 0, 4]
    assert t.loc[0, "n_errors"] == 2 and t.loc[0, "accuracy"] == pytest.approx(1 / 3)
    assert np.isnan(t.loc[1, "accuracy"])
    assert t.loc[4, "n_errors"] == 2 and t.loc[4, "accuracy"] == 0.5  # 1.0 in last bin
    assert t["n_errors"].sum() == 4
    assert t["share_of_errors"].sum() == pytest.approx(1.0)
    assert t.loc[4, "share_of_errors"] == 0.5


def test_confidence_bin_edges_lower_inclusive():
    t = confidence_table([1, 1], [0.6, 0.9])  # conf exactly on edges 0.6 and 0.9
    assert list(t["n"]) == [0, 1, 0, 0, 1]


def test_agreement_table():
    p = pd.DataFrame(
        {"label": [1, 1, 0, 0, 1], "pred_a": [1, 1, 1, 1, 0], "pred_b": [1, 0, 0, 1, 0]}
    )
    t = agreement_table(p, "a", "b").set_index("category")
    assert t.loc["both right", "n"] == 1
    assert t.loc["only a right", "n"] == 1
    assert t.loc["only b right", "n"] == 1
    assert t.loc["both wrong", "n"] == 2
    assert t["n"].sum() == 5 and t["share"].sum() == pytest.approx(1.0)


class _Tok:
    """Whitespace tokenizer stub: ids are word indices into a vocab."""

    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=False, truncation=False):
        ids = [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]
        return {"input_ids": ids}

    def decode(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv[i] for i in ids)


def test_kept_text_head_tail_and_head():
    tok = _Tok()
    text = " ".join(f"w{i}" for i in range(40))
    assert kept_text("short one", tok, 16, "head") == "short one"
    ht = kept_text(text, tok, 16, "head_tail")  # budget 14: 4 head + 10 tail
    assert ht.startswith("w0 w1 w2 w3 [...] w30") and ht.endswith("w39")
    assert kept_text(text, tok, 16, "head") == " ".join(f"w{i}" for i in range(14))
