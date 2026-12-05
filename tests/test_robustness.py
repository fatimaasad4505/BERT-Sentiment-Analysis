"""Robustness sentence inventory and summary helper."""

import pandas as pd

from src.explain import robustness_summary
from src.robustness import NEGATION_PAIRS, robustness_frame


def test_counts_and_columns():
    df = robustness_frame()
    assert list(df.columns) == ["set", "item_id", "text", "label", "pair_id"]
    assert df["set"].value_counts().to_dict() == {"negation": 16, "out_of_domain": 8, "sarcasm": 4}
    assert df["item_id"].is_unique
    assert (df[df["set"] == "sarcasm"]["label"] == 0).all()
    assert df[df["set"] != "negation"]["pair_id"].isna().all()


def test_negation_pairs_have_opposite_labels():
    assert len(NEGATION_PAIRS) == 8
    for _, y0, _, y1 in NEGATION_PAIRS:
        assert {y0, y1} == {0, 1}
    neg = robustness_frame().query("set == 'negation'")
    for _, g in neg.groupby("pair_id"):
        assert len(g) == 2 and g["label"].nunique() == 2


def test_summary_pairs_need_both_sentences_right():
    df = robustness_frame()
    for k in ("bert", "distilbert", "svm"):
        df[f"pred_{k}"] = df["label"]  # perfect model
    df.loc[df["item_id"] == "neg_1_flip", "pred_svm"] = 1  # SVM misses one sentence of pair 1
    s = robustness_summary(df).set_index(["model", "set", "metric"])
    assert s.loc[("bert", "negation", "pairs_flipped_correctly"), "n_correct"] == 8
    assert s.loc[("svm", "negation", "pairs_flipped_correctly"), "n_correct"] == 7
    assert s.loc[("svm", "negation", "accuracy"), "n_correct"] == 15
    assert isinstance(s, pd.DataFrame)
