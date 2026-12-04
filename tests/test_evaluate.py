import numpy as np

from src.evaluate import classification_metrics, positive_scores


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
