"""Phase 5B: the TF-IDF baselines in the CPU demo, with the same interface as the transformers.

Loads only from local folders. Never touches the test split. May import sklearn / scipy / joblib.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import LABEL_NAMES
from src.data import clean_classical
from src.demo_model import validate_text
from src.explain import occlusion_with_scorer, segment_text

_P_CLIP = 1e-6


@dataclass
class DemoBaseline:
    key: str
    display_name: str
    pipeline: Any
    info: dict[str, Any]


def load_demo_baseline(key: str, folder: str | Path) -> DemoBaseline:
    """Load `folder/model.joblib` + `demo_config.json`; the installed sklearn must match the exporting one."""
    import joblib
    import sklearn
    from sklearn.exceptions import InconsistentVersionWarning

    folder = Path(folder)
    with open(folder / "demo_config.json", encoding="utf-8") as f:
        info = json.load(f)
    if sklearn.__version__ != info["sklearn_version"]:
        raise RuntimeError(
            f"scikit-learn {sklearn.__version__} is installed but {key!r} was saved with "
            f"{info['sklearn_version']}: install the version pinned in requirements-demo.txt."
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        pipeline = joblib.load(folder / "model.joblib")
    return DemoBaseline(key=key, display_name=info["display_name"], pipeline=pipeline, info=info)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _P_CLIP, 1.0 - _P_CLIP)
    return np.log(p / (1.0 - p))


def baseline_scores(db: DemoBaseline, texts: list[str]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """`(pred, prob_pos, score)` for raw texts (`clean_classical` is applied here).

    prob_pos is None for the SVM; score is log-odds (lr, nb) or the SVM decision function (margin).
    """
    cleaned = [clean_classical(t) for t in texts]
    X = db.pipeline[:-1].transform(cleaned)
    clf = db.pipeline[-1]
    pred = np.asarray(clf.predict(X)).astype(int)
    if hasattr(clf, "predict_proba"):
        prob = np.asarray(clf.predict_proba(X)[:, 1], dtype=float)
        return pred, prob, _logit(prob)
    return pred, None, np.asarray(clf.decision_function(X), dtype=float)


def predict_one_baseline(db: DemoBaseline, text: str) -> dict[str, Any]:
    text = validate_text(text)
    t0 = time.perf_counter()
    pred, prob, score = baseline_scores(db, [text])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    p = int(pred[0])
    return {
        "prob_pos": None if prob is None else float(prob[0]),
        "pred": p,
        "label": LABEL_NAMES[p],
        "n_tokens": None,
        "truncation_note": "",
        "score": float(score[0]),
        "score_kind": db.info["score_kind"],
        "n_words": sum(k == "word" for _, k in segment_text(text)),
        "latency_ms": latency_ms,
    }


def explain_one_baseline(db: DemoBaseline, text: str, max_words: int | None = None) -> list[tuple[str, float | None]]:
    """Occlusion highlights in score units (log-odds for lr/nb, margin for svm); positive = towards positive."""
    text = validate_text(text)
    if max_words is None:
        max_words = db.info["explain_max_words"]
    return occlusion_with_scorer(text, lambda ts: baseline_scores(db, ts)[2], int(max_words))


__all__ = ["DemoBaseline", "baseline_scores", "explain_one_baseline", "load_demo_baseline", "predict_one_baseline"]
