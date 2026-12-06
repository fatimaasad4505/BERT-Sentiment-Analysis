"""Phase 5B: one interface for all five demo models (2 transformers, 3 TF-IDF baselines).

Never touches the test split. May import sklearn (via `src.demo_baselines`).
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from src.config import DEMO_ALL_KEYS, DEMO_BASELINE_KEYS, DEMO_MODELS_DIR, DEMO_TRANSFORMER_KEYS
from src.demo_baselines import explain_one_baseline, load_demo_baseline, predict_one_baseline
from src.demo_model import (
    explain_one,
    load_demo_model,
    predict_one,
    resolve_model_source,
    validate_text,
)
from src.explain import segment_text

RESULT_KEYS = (
    "key", "display_name", "kind", "pred", "label", "prob_pos", "score", "score_kind",
    "n_tokens", "n_words", "truncation_note", "latency_ms",
)
COMPARE_COLUMNS = ["Model", "Type", "Prediction", "Confidence", "Test accuracy", "Test F1", "Time (ms)"]
_P_CLIP = 1e-6


def load_any(key: str, hub_user: str | None = None) -> Any:
    if key in DEMO_TRANSFORMER_KEYS:
        return load_demo_model(key, resolve_model_source(key, DEMO_MODELS_DIR, hub_user), "cpu")
    if key in DEMO_BASELINE_KEYS:
        folder = DEMO_MODELS_DIR / key
        if not (folder / "demo_config.json").exists():
            raise FileNotFoundError(f"Baseline {key!r} not found: copy the exported folder to {folder}")
        return load_demo_baseline(key, folder)
    raise ValueError(f"Unknown model key {key!r}")


def _kind(m: Any) -> str:
    return m.info["kind"]


def predict_any(m: Any, text: str) -> dict[str, Any]:
    if _kind(m) == "transformer":
        r = predict_one(m, text)
        p = min(max(r["prob_pos"], _P_CLIP), 1.0 - _P_CLIP)
        n_words = sum(k == "word" for _, k in segment_text(validate_text(text)))
        r = {**r, "score": math.log(p / (1.0 - p)), "score_kind": m.info["score_kind"], "n_words": n_words}
    elif _kind(m) == "classical":
        r = predict_one_baseline(m, text)
    else:
        raise ValueError(f"Unknown model kind {_kind(m)!r}")
    return {"key": m.key, "display_name": m.display_name, "kind": _kind(m), **{k: r[k] for k in RESULT_KEYS[3:]}}


def explain_any(m: Any, text: str, max_words: int | None = None) -> list[tuple[str, float | None]]:
    if _kind(m) == "transformer":
        return explain_one(m, text, max_words)
    return explain_one_baseline(m, text, max_words)


def confidence_text(result: dict[str, Any]) -> str:
    if result["prob_pos"] is not None:
        return f"P(positive) = {result['prob_pos']:.3f}"
    return f"margin = {result['score']:+.2f} (no probability)"


def compare_all(models: dict[str, Any], text: str) -> pd.DataFrame:
    text = validate_text(text)
    rows = []
    for key in DEMO_ALL_KEYS:
        if key not in models:
            continue
        m = models[key]
        r = predict_any(m, text)
        t = m.info["test"]
        rows.append({
            "Model": r["display_name"],
            "Type": "Transformer" if r["kind"] == "transformer" else "TF-IDF",
            "Prediction": r["label"].capitalize(),
            "Confidence": confidence_text(r),
            "Test accuracy": round(float(t["accuracy"]), 4),
            "Test F1": round(float(t["f1"]), 4),
            "Time (ms)": round(float(r["latency_ms"]), 1),
        })
    return pd.DataFrame(rows, columns=COMPARE_COLUMNS)


def agreement_sentence(df: pd.DataFrame) -> str:
    n = len(df)
    preds = list(df["Prediction"])
    ref_i = next((i for i, name in enumerate(df["Model"]) if name == "BERT-base"), 0)
    ref = preds[ref_i]
    others = [name for name, p in zip(df["Model"], preds, strict=True) if p != ref]
    if not others:
        return f"All {n} models say {ref}."
    majority = max(set(preds), key=preds.count)
    k = preds.count(majority)
    if k * 2 == n:  # tie: report relative to the reference model
        majority, k = ref, preds.count(ref)
    dissent = [name for name, p in zip(df["Model"], preds, strict=True) if p != majority]
    ref_name = df["Model"].iloc[ref_i]
    who = " and ".join(dissent)
    verb = "disagrees" if len(dissent) == 1 else "disagree"
    suffix = f" with {ref_name}." if df["Model"].iloc[ref_i] not in dissent else " with the majority."
    return f"{k} of {n} models say {majority}. {who} {verb}{suffix}"
