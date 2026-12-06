"""Frozen-model inference (Phase 4, reused by the Phase 5 demo). Knows nothing about the test split.

Transformers: plain, order-preserving batching (no Trainer, no DataLoader shuffling, no length
sorting). Baselines: `clean_classical` is applied inside `predict_baseline`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.bert_data import encode_texts
from src.config import (
    BASELINES_MODELS_DIR,
    BERT_RESULTS_DIR,
    BERT_RUNS_DIR,
    PHASE4_MODELS,
    ROOT,
)

TRANSFORMER_SELECTION_KEYS = {"bert": "best_bert", "distilbert": "distilbert"}
_CHUNK_BATCHES = 16  # texts are tokenised in chunks of 16 batches, then batched consecutively


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_run(model_key: str) -> dict[str, Any]:
    """run_id, model_dir (absolute), max_len, strategy of a transformer, from selection.json."""
    if model_key not in TRANSFORMER_SELECTION_KEYS:
        raise ValueError(f"Unknown transformer key {model_key!r}; expected {list(TRANSFORMER_SELECTION_KEYS)}")
    sel = _read_json(BERT_RESULTS_DIR / "selection.json")
    entry = sel[TRANSFORMER_SELECTION_KEYS[model_key]]
    run_id = entry["run_id"]
    cfg = _read_json(BERT_RUNS_DIR / run_id / "config.json")
    return {
        "run_id": run_id,
        "max_len": int(cfg["max_len"]),
        "strategy": str(cfg["strategy"]),
        "model_dir": ROOT / entry["model_dir"],
    }


def load_transformer(model_key: str, device: str) -> tuple[Any, Any, dict[str, Any]]:
    """Load model (fp32 weights, eval mode, on `device`) and fast tokenizer of a selected run."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    info = resolve_run(model_key)
    model_dir = info["model_dir"]
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True, local_files_only=True)
    if not getattr(tokenizer, "is_fast", True):
        raise RuntimeError("Expected a fast tokenizer")
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), dtype=torch.float32, local_files_only=True
    )
    model.to(device).eval()
    return model, tokenizer, info


def predict_transformer(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    max_len: int,
    strategy: str,
    batch_size: int,
    device: str,
    fp16: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pred, prob_pos, n_tokens), all in exactly the input order.

    pred = (prob_pos >= 0.5). n_tokens = untruncated length incl. [CLS]/[SEP]. fp16 only has an
    effect on CUDA (autocast); the softmax is always float32.
    """
    import torch

    texts = list(texts)
    use_amp = bool(fp16) and str(device).startswith("cuda")
    probs: list[np.ndarray] = []
    n_tok: list[int] = []
    chunk = batch_size * _CHUNK_BATCHES
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), chunk):
            enc = encode_texts(texts[start : start + chunk], tokenizer, max_len, strategy)
            n_tok.extend(enc["n_tokens"])
            keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
            n = len(enc["input_ids"])
            for b in range(0, n, batch_size):
                feats = [{k: enc[k][i] for k in keys} for i in range(b, min(b + batch_size, n))]
                batch = tokenizer.pad(feats, padding=True, return_tensors="pt")
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(**batch).logits
                p = torch.softmax(logits.float(), dim=-1)[:, 1]
                probs.append(p.cpu().numpy())
    prob_pos = np.concatenate(probs).astype(np.float64) if probs else np.zeros(0)
    pred = (prob_pos >= 0.5).astype(int)
    return pred, prob_pos, np.asarray(n_tok, dtype=int)


def load_baseline(key: str) -> Any:
    """Load a saved TF-IDF pipeline (expects `clean_classical` text; see `predict_baseline`)."""
    if key not in ("nb", "lr", "svm"):
        raise ValueError(f"Unknown baseline key {key!r}")
    return joblib.load(BASELINES_MODELS_DIR / f"{key}.joblib")


def predict_baseline(pipeline: Any, raw_texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(pred, score) for raw review texts; `clean_classical` is applied here.

    The TF-IDF step runs once; pred/score come from the final estimator (identical to
    `pipeline.predict` / `positive_scores(pipeline, ...)`).
    """
    from src.data import clean_classical
    from src.evaluate import positive_scores

    cleaned = [clean_classical(t) for t in raw_texts]
    X = pipeline[:-1].transform(cleaned)
    clf = pipeline[-1]
    return np.asarray(clf.predict(X)).astype(int), positive_scores(clf, X)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weight_files(model_dir: Path) -> list[Path]:
    """Weight file(s) of a saved transformer (`*.safetensors`, else `pytorch_model*.bin`)."""
    files = sorted(model_dir.glob("*.safetensors"))
    return files or sorted(model_dir.glob("pytorch_model*.bin"))


def model_fingerprints() -> dict[str, dict[str, str]]:
    """{model_key: {relative file path: sha256}} for the 5 Phase 4 models."""
    out: dict[str, dict[str, str]] = {}
    for key in PHASE4_MODELS:
        if key in TRANSFORMER_SELECTION_KEYS:
            files = weight_files(resolve_run(key)["model_dir"])
        else:
            files = [BASELINES_MODELS_DIR / f"{key}.joblib"]
        if not files:
            raise FileNotFoundError(f"No weight file found for {key!r}")
        out[key] = {f.relative_to(ROOT).as_posix(): sha256_file(f) for f in files}
    return out
