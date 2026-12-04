import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.evaluate import (
    accuracy_by_bucket,
    agreement_stats,
    bucket_labels,
    classification_metrics,
    mcnemar_exact,
    positive_scores,
)


def test_classification_metrics_hand_computed():
    m = classification_metrics([0, 0, 1, 1, 1], [0, 1, 1, 1, 0])
    assert m["accuracy"] == 0.6
    assert m["precision"] == round(2 / 3, 4)
    assert m["recall"] == round(2 / 3, 4)
    assert m["f1"] == round(2 / 3, 4)
    assert m["confusion_matrix"] == [[1, 1], [1, 2]]
    assert m["roc_auc"] is None
    assert m["n"] == 5


def test_roc_auc_with_scores():
    m = classification_metrics([0, 0, 1, 1], [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["roc_auc"] == 1.0


def test_zero_division_is_zero():
    m = classification_metrics([0, 1], [0, 0])
    assert m["precision"] == 0.0 and m["f1"] == 0.0


class _Proba:
    def predict_proba(self, X):
        return np.array([[0.7, 0.3], [0.1, 0.9]])


class _Decision:
    def decision_function(self, X):
        return np.array([-1.5, 2.0])


def test_positive_scores_both_kinds():
    assert positive_scores(_Proba(), None).tolist() == [0.3, 0.9]
    assert positive_scores(_Decision(), None).tolist() == [-1.5, 2.0]


# ----------------------------------------------------------------------- Phase 2B helpers
def test_bucket_labels():
    assert bucket_labels() == ["≤128", "129–256", "257–512", ">512"]


def test_accuracy_by_bucket_edges_inclusive_and_values():
    lengths = [128, 129, 256, 257, 512, 513, 100, 600]
    y = [1, 1, 1, 1, 1, 1, 0, 0]
    pred_a = [1, 0, 1, 1, 0, 1, 0, 1]
    t = accuracy_by_bucket(y, {"a": pred_a}, lengths)
    got = t.set_index("bucket")

    # buckets: ≤128 -> idx 0 (128) and 6 (100); 129–256 -> 1, 2; 257–512 -> 3, 4; >512 -> 5, 7
    assert got["n"].tolist() == [2, 2, 2, 2]
    assert got["accuracy"].tolist() == [1.0, 0.5, 0.5, 0.5]
    assert t["model"].unique().tolist() == ["a"]


def test_accuracy_by_bucket_empty_bucket_and_multiple_models():
    t = accuracy_by_bucket([1, 0], {"a": [1, 0], "b": [0, 0]}, [10, 20])
    assert t[(t.model == "a") & (t.bucket == ">512")]["n"].iloc[0] == 0
    assert pd.isna(t[(t.model == "a") & (t.bucket == ">512")]["accuracy"].iloc[0])
    assert t[(t.model == "b") & (t.bucket == "≤128")]["accuracy"].iloc[0] == 0.5


def test_accuracy_by_bucket_length_mismatch():
    with pytest.raises(ValueError):
        accuracy_by_bucket([1, 0], {"a": [1, 0]}, [10])


def test_mcnemar_exact_counts_and_p():
    y = np.array([1] * 20)
    a = np.array([1] * 15 + [0] * 5)   # correct on first 15
    b = np.array([0] * 5 + [1] * 15)   # correct on last 15
    r = mcnemar_exact(y, a, b)
    # a right & b wrong: first 5; a wrong & b right: last 5; both right: 10
    assert (r["b"], r["c"], r["n_discordant"]) == (5, 5, 10)
    assert r["p_value"] == 1.0


def test_mcnemar_exact_matches_binomtest_and_is_symmetric():
    y = np.ones(40, dtype=int)
    a = np.array([1] * 30 + [0] * 10)
    b = np.array([1] * 20 + [0] * 20)  # a right & b wrong: 10; a wrong & b right: 0
    r = mcnemar_exact(y, a, b)
    assert (r["b"], r["c"]) == (10, 0)
    assert r["p_value"] == pytest.approx(stats.binomtest(0, 10, 0.5).pvalue)
    assert r["p_value"] == pytest.approx(2 * 0.5**10)
    r2 = mcnemar_exact(y, b, a)
    assert (r2["b"], r2["c"]) == (0, 10) and r2["p_value"] == r["p_value"]


def test_mcnemar_exact_no_discordant():
    r = mcnemar_exact([1, 0, 1], [1, 0, 0], [1, 0, 0])
    assert r["n_discordant"] == 0 and r["p_value"] == 1.0


def test_most_confident_errors():
    from src.evaluate import most_confident_errors

    df = pd.DataFrame({
        "label": [0, 0, 0, 1, 1, 1, 1],
        "pred": [1, 1, 0, 0, 0, 1, 0],
        "score": [0.9, 0.4, -2.0, -0.5, -1.5, 3.0, -0.1],
    })
    fp, fn = most_confident_errors(df, n=1)
    assert fp["score"].tolist() == [0.9]
    assert fn["score"].tolist() == [-1.5]
    fp2, fn2 = most_confident_errors(df, n=5)
    assert len(fp2) == 2 and len(fn2) == 3 and fn2["score"].is_monotonic_increasing


def test_agreement_stats():
    y = [1, 1, 0, 0]
    preds = {"a": [1, 1, 0, 1], "b": [1, 0, 0, 1], "c": [1, 1, 0, 1]}
    s = agreement_stats(y, preds)
    # agree on reviews 0 (all 1), 2 (all 0), 3 (all 1); disagree on review 1
    assert s["n_agree"] == 3 and s["n_disagree"] == 1
    assert s["pct_agree"] == 75.0
    assert s["acc_agreed"] == pytest.approx(2 / 3)       # review 3 agreed but wrong
    assert s["acc_disagreed_mean_model"] == pytest.approx(2 / 3)  # a, c right; b wrong
