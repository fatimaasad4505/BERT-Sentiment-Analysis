"""Offline unit tests for the non-plotting helpers in src.eda (synthetic data only)."""

import json
import math
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from src import eda


def _df(texts, labels):
    return pd.DataFrame(
        {
            "review_id": [f"train_{i:05d}" for i in range(len(texts))],
            "text": texts,
            "text_clean": texts,
            "label": labels,
        }
    )


def test_class_balance_table():
    splits = {"train": _df(["a", "b", "c"], [0, 1, 1]), "val": _df(["a", "b"], [0, 1])}
    t = eda.class_balance_table(splits)
    row = t[(t["split"] == "train") & (t["label"] == 1)].iloc[0]
    assert row["count"] == 2
    assert row["pct"] == pytest.approx(100 * 2 / 3)
    assert t.groupby("split")["pct"].sum().tolist() == pytest.approx([100.0, 100.0])


def test_noise_stats():
    df = _df(["a<br />b", "x &amp; y", "see http://x.com", "WWW.foo", "plain"], [0] * 5)
    s = eda.noise_stats(df)
    assert s["pct_br"] == pytest.approx(20.0)
    assert s["pct_html_entity"] == pytest.approx(20.0)
    assert s["pct_url"] == pytest.approx(40.0)


def test_word_counts_and_describe():
    df = _df(["one two three", "one", "a b c d e"], [0, 1, 0])
    w = eda.word_counts(df)
    assert w.tolist() == [3, 1, 5]
    d = eda.describe_lengths(w)
    assert d["mean"] == pytest.approx(3.0)
    assert d["median"] == 3.0 and d["max"] == 5.0 and d["min"] == 1.0
    tbl = eda.describe_table({"x": w, "y": w})
    assert list(tbl.index) == ["x", "y"] and "p99" in tbl.columns


def test_pct_over_is_strict():
    lens = [100, 128, 129, 300, 600]
    r = eda.pct_over(lens, [128, 256, 512])
    assert r == {128: 60.0, 256: 40.0, 512: 20.0}


def test_pct_tokens_discarded():
    lens = [100, 300, 600]  # total 1000
    assert eda.pct_tokens_discarded(lens, 256) == pytest.approx(100 * (44 + 344) / 1000)
    assert eda.pct_tokens_discarded(lens, 512) == pytest.approx(100 * 88 / 1000)
    assert eda.pct_tokens_discarded(lens, 1000) == 0.0


def test_mann_whitney_effect_size():
    a = np.arange(100, 200)
    b = np.arange(0, 100)
    r = eda.mann_whitney(a, b)
    assert r["rank_biserial_r"] == pytest.approx(1.0)
    assert r["U"] == pytest.approx(100 * 100)
    assert eda.mann_whitney(b, a)["rank_biserial_r"] == pytest.approx(-1.0)
    same = eda.mann_whitney(a, a)
    assert same["rank_biserial_r"] == pytest.approx(0.0)
    assert same["p_value"] > 0.9


def test_rank_biserial_label():
    assert eda.rank_biserial_label(0.05) == "negligible"
    assert eda.rank_biserial_label(-0.2) == "small"
    assert eda.rank_biserial_label(0.4) == "medium"
    assert eda.rank_biserial_label(-0.8) == "large"


def test_ngram_counts():
    texts = ["good movie good", "bad movie"]
    assert eda.unigram_counts(texts)["good"] == 2
    assert "movie" not in eda.unigram_counts(texts, exclude={"movie"})
    bi = eda.bigram_counts(texts)
    assert bi["good movie"] == 1 and bi["movie good"] == 1 and bi["bad movie"] == 1


def test_top_n_tie_break_alphabetical():
    top = eda.top_n(Counter({"b": 3, "a": 3, "c": 1}), 2)
    assert top["term"].tolist() == ["a", "b"]


def test_log_odds_table():
    pos = Counter({"great": 90, "movie": 100, "rare": 3})
    neg = Counter({"awful": 90, "movie": 100, "rare": 3})
    t = eda.log_odds_table(pos, neg, min_total=50)
    assert set(t["word"]) == {"great", "awful", "movie"}  # 'rare' filtered out
    lo = t.set_index("word")["log_odds"]
    assert lo["great"] > 0 > lo["awful"]
    assert lo["great"] == pytest.approx(-lo["awful"])  # symmetric corpora
    assert abs(lo["movie"]) < 1e-9
    v, n = 4, 193
    assert lo["great"] == pytest.approx(math.log(91 / (n + v)) - math.log(1 / (n + v)), rel=1e-9)
    top = eda.top_distinctive(t, 1)
    assert top["positive"]["word"].tolist() == ["great"]
    assert top["negative"]["word"].tolist() == ["awful"]


def _wlo_corpus():
    pos = ["great fun", "great fine", "great fine fun", "fine fun", "rare great"] * 10
    neg = ["awful fine", "awful fun", "awful fine fun", "fine fun", "rare awful"] * 10
    pos += ["onlyhere fine"] * 2  # doc freq 2 < min_df
    return pos, neg


def test_weighted_log_odds_sign_and_magnitude():
    pos, neg = _wlo_corpus()
    t = eda.weighted_log_odds_table(pos, neg, min_df=20).set_index("word")
    assert t.loc["great", "z"] > 3 > -3 > t.loc["awful", "z"]
    assert t.loc["great", "z"] == pytest.approx(-t.loc["awful", "z"], rel=0.05)


def test_weighted_log_odds_equal_rates_near_zero():
    pos, neg = _wlo_corpus()
    t = eda.weighted_log_odds_table(pos, neg, min_df=20).set_index("word")
    assert abs(t.loc["rare", "z"]) < abs(t.loc["great", "z"]) / 5
    assert t.loc["fun", "z"] == pytest.approx(0.0, abs=1.0)


def test_weighted_log_odds_min_df_excludes_rare_words():
    pos, neg = _wlo_corpus()
    assert "onlyhere" not in set(eda.weighted_log_odds_table(pos, neg, min_df=20)["word"])
    assert "onlyhere" in set(eda.weighted_log_odds_table(pos, neg, min_df=2)["word"])


def test_top_distinctive_z_column():
    pos, neg = _wlo_corpus()
    t = eda.weighted_log_odds_table(pos, neg, min_df=20)
    top = eda.top_distinctive(t, 1, col="z")
    assert top["positive"]["word"].tolist() == ["great"]
    assert top["negative"]["word"].tolist() == ["awful"]


def test_contradiction_candidates():
    texts = ["great great awful", "awful awful great", "great fine", "awful bad"]
    train = _df(texts, [0, 1, 1, 0])
    train.loc[3, "text_clean"] = "x" * 2000  # too long -> excluded
    out = eda.contradiction_candidates(train, pd.Series(texts), {"great"}, {"awful"}, top_k=1)
    neg = out[out["label"] == 0].iloc[0]
    # negative review 0 has 2 positive-class words and 1 own word -> score 1; review 3 too long
    assert neg["review_id"] == "train_00000" and neg["score"] == 1
    pos = out[out["label"] == 1].iloc[0]
    assert pos["review_id"] == "train_00001" and pos["score"] == 1
    assert (out["text_clean"].str.len() < 1500).all()


def test_negation_phrase_counts():
    df = _df(["Not good at all", "not bad, not Great", "nothing good", "it is NOT worth it"],
             [0, 1, 0, 0])
    t = eda.negation_phrase_counts(df).set_index("phrase")
    assert t.loc["not good", "negative"] == 1 and t.loc["not good", "positive"] == 0
    assert t.loc["not bad", "positive"] == 1
    assert t.loc["not great", "positive"] == 1
    assert t.loc["not worth", "negative"] == 1


def test_sample_reviews_deterministic():
    df = _df([f"r{i}" for i in range(20)], [i % 2 for i in range(20)])
    a, b = eda.sample_reviews(df), eda.sample_reviews(df)
    assert a.equals(b) and len(a) == 6
    assert a.groupby("label").size().tolist() == [3, 3]


def test_round_floats_and_save_json(tmp_path):
    obj = {"a": np.float64(1.234567), "b": [np.int64(3), 2.00001], "c": {"d": "é"}}
    assert eda.round_floats(obj) == {"a": 1.2346, "b": [3, 2.0], "c": {"d": "é"}}
    p = eda.save_json(obj, tmp_path / "x" / "o.json")
    assert json.loads(p.read_text(encoding="utf-8"))["c"]["d"] == "é"
