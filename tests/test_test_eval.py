"""Phase 4A helper tests (synthetic data only) and test-split source hygiene."""

import inspect
import re
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

import src.test_eval as te
from src.test_eval import (
    bootstrap_ci,
    holm,
    n_learned_weights,
    paired_bootstrap_diff,
    train_overlap_mask,
)

SRC = Path(__file__).resolve().parent.parent / "src"


def _toy(n=300, acc=0.85, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    flip = rng.random(n) > acc
    return y, np.where(flip, 1 - y, y)


@pytest.mark.parametrize("metric", ["accuracy", "f1"])
def test_bootstrap_ci_reproducible_and_contains_estimate(metric):
    y, p = _toy()
    a = bootstrap_ci(y, p, metric, n_boot=300, seed=42)
    assert a == bootstrap_ci(y, p, metric, n_boot=300, seed=42)
    assert a[0] < a[1]
    from sklearn.metrics import accuracy_score, f1_score

    point = accuracy_score(y, p) if metric == "accuracy" else f1_score(y, p)
    assert a[0] <= point <= a[1]


@pytest.mark.parametrize("metric", ["accuracy", "f1"])
def test_bootstrap_ci_perfect_predictions(metric):
    y, _ = _toy()
    assert bootstrap_ci(y, y, metric, n_boot=100, seed=42) == (1.0, 1.0)


def test_bootstrap_ci_bad_metric():
    y, p = _toy(20)
    with pytest.raises(ValueError):
        bootstrap_ci(y, p, "auc", n_boot=10)


@pytest.mark.parametrize("metric", ["accuracy", "f1"])
def test_paired_bootstrap_identical_predictions(metric):
    y, p = _toy()
    d = paired_bootstrap_diff(y, p, p.copy(), metric, n_boot=200, seed=42)
    assert d["mean_diff"] == 0.0 and (d["ci_low"], d["ci_high"]) == (0.0, 0.0)
    assert d["share_le_0"] == 1.0


def test_paired_bootstrap_better_model():
    y, good = _toy(500, acc=0.95, seed=1)
    _, bad = _toy(500, acc=0.70, seed=2)
    bad = np.where(np.random.default_rng(3).random(500) < 0.3, 1 - y, y)
    d = paired_bootstrap_diff(y, good, bad, "accuracy", n_boot=300, seed=42)
    assert d["mean_diff"] > 0.1 and d["ci_low"] > 0 and d["share_le_0"] == 0.0


def test_holm_hand_worked():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    assert list(adj) == ["a", "b", "c"]
    assert holm({"x": 0.9, "y": 0.8})["x"] == 1.0 or holm({"x": 0.9, "y": 0.8})["x"] <= 1.0
    assert max(holm({"x": 0.9, "y": 0.8}).values()) <= 1.0


def test_n_learned_weights():
    X = np.array([[0, 1, 2], [3, 0, 1], [1, 1, 0], [0, 4, 1]], dtype=float)
    y = np.array([0, 1, 0, 1])
    lr = LogisticRegression().fit(X, y)
    assert n_learned_weights(lr) == 3 + 1
    assert n_learned_weights(LinearSVC().fit(X, y)) == 3 + 1
    assert n_learned_weights(MultinomialNB().fit(X, y)) == 2 * 3 + 2

    class Fake:
        def num_parameters(self):
            return 123

    assert n_learned_weights(Fake()) == 123


def test_train_overlap_mask():
    import pandas as pd

    tr = pd.DataFrame({"text": ["Hello <br /> World", "other"]})
    va = pd.DataFrame({"text": ["a val review"]})
    te_df = pd.DataFrame({"text": ["hello   world", "A VAL review", "unseen"]})
    assert list(train_overlap_mask(te_df, tr, va)) == [True, True, False]


def test_done_marker_guard_blocks_rerun(tmp_path, monkeypatch):
    marker = tmp_path / "TEST_EVAL_DONE.json"
    marker.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(te, "TEST_DONE_MARKER", marker)

    def boom(*a, **k):
        raise AssertionError("must not touch data or models when the marker exists")

    monkeypatch.setattr(te, "load_splits", boom)
    monkeypatch.setattr(te, "model_fingerprints", boom)
    monkeypatch.setattr(te, "load_transformer", boom)
    with pytest.raises(SystemExit) as e:
        te.run_test_evaluation()
    assert e.value.code == 1
    assert marker.read_text(encoding="utf-8") == "{}"


def test_only_test_eval_requests_the_test_split():
    for path in SRC.glob("*.py"):
        if path.name in ("test_eval.py", "data.py"):  # data.py defines load_splits itself
            continue
        if path.name == "explain.py":  # Phase 4C: loads test *text* for the 6 explanation examples only
            assert 'load_splits(("test",))' in path.read_text(encoding="utf-8")
            continue
        src = path.read_text(encoding="utf-8")
        for call in re.findall(r"load_splits\([^)]*\)", src):
            assert "test" not in call or call.startswith("load_splits(splits"), (path.name, call)
    assert '"test"' in inspect.getsource(te.run_test_evaluation)


def test_validation_gate_never_touches_test_split():
    src = inspect.getsource(te.check_validation_reproduction)
    assert "load_splits((\"train\", \"val\"))" in src
    assert not re.search(r"""['"]test['"]""", src)
