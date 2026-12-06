"""CPU demo inference (Phase 5A): load an exported demo model and predict / explain one review.

Import path is deliberately light: no `datasets`, `sklearn`, `matplotlib`, `seaborn` or `jupytext`.
Never touches the test split.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import DEMO_MAX_CHARS, DEMO_MODELS_DIR, HF_REPO_NAMES, LABEL_NAMES
from src.data import clean_light
from src.explain import occlusion_highlights
from src.inference import predict_transformer


@dataclass
class DemoModel:
    key: str
    display_name: str
    model: Any
    tokenizer: Any
    max_len: int
    strategy: str
    device: str
    info: dict[str, Any]


def resolve_model_source(key: str, local_root: Path = DEMO_MODELS_DIR, hub_user: str | None = None) -> str:
    """Local folder if `local_root/key/demo_config.json` exists, else the Hub repo id, else an error."""
    folder = Path(local_root) / key
    if (folder / "demo_config.json").exists():
        return str(folder)
    if hub_user:
        return f"{hub_user}/{HF_REPO_NAMES[key]}"
    raise FileNotFoundError(
        f"No demo model for {key!r}: copy the exported folder to {folder} "
        f"(it must contain demo_config.json), or pass the Hugging Face user name that hosts "
        f"{HF_REPO_NAMES[key]!r}."
    )


def load_demo_model(key: str, source: str | Path, device: str = "cpu") -> DemoModel:
    """Load from a local folder, or treat `source` as a Hub repo id and download it."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    folder = Path(source)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(str(source)))
    with open(folder / "demo_config.json", encoding="utf-8") as f:
        info = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(str(folder), use_fast=True)
    if not getattr(tokenizer, "is_fast", True):
        raise RuntimeError("Expected a fast tokenizer")
    model = AutoModelForSequenceClassification.from_pretrained(str(folder), dtype=torch.float32)
    model.eval().to(device)
    return DemoModel(
        key=key,
        display_name=info["display_name"],
        model=model,
        tokenizer=tokenizer,
        max_len=int(info["max_len"]),
        strategy=str(info["strategy"]),
        device=device,
        info=info,
    )


def validate_text(text: str) -> str:
    """Stripped text; ValueError for empty or longer than DEMO_MAX_CHARS."""
    text = (text or "").strip()
    if not text:
        raise ValueError("Please enter a review.")
    if len(text) > DEMO_MAX_CHARS:
        raise ValueError(
            f"The review has {len(text):,} characters; the limit is {DEMO_MAX_CHARS:,} (DEMO_MAX_CHARS)."
        )
    return text


def truncation_note(n_tokens: int, max_len: int, strategy: str) -> str:
    """"" if the review fits; otherwise which tokens the model reads (same rule as `truncate_ids`)."""
    if n_tokens <= max_len:
        return ""
    budget = max_len - 2
    if strategy == "head":
        return f"This review has {n_tokens} tokens; the model reads the first {budget}."
    head = max_len // 4
    tail = budget - head
    return f"This review has {n_tokens} tokens; the model reads the first {head} and the last {tail}."


def predict_one(dm: DemoModel, text: str) -> dict[str, Any]:
    """Predict one review on `dm.device` (fp32, batch size 1)."""
    text = validate_text(text)
    t0 = time.perf_counter()
    pred, prob, n_tok = predict_transformer(
        dm.model, dm.tokenizer, [clean_light(text)], dm.max_len, dm.strategy, 1, dm.device, False
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    n = int(n_tok[0])
    return {
        "prob_pos": float(prob[0]),
        "pred": int(pred[0]),
        "label": LABEL_NAMES[int(pred[0])],
        "n_tokens": n,
        "truncation_note": truncation_note(n, dm.max_len, dm.strategy),
        "latency_ms": latency_ms,
    }


def explain_one(dm: DemoModel, text: str, max_words: int | None = None) -> list[tuple[str, float | None]]:
    """Log-odds occlusion highlights (see `src.explain.occlusion_highlights`)."""
    text = validate_text(text)
    if max_words is None:
        max_words = dm.info["explain_max_words"]
    if max_words is None:
        raise ValueError("explain_max_words is not set in demo_config.json (run `export_demo timing`)")
    return occlusion_highlights(
        text, dm.model, dm.tokenizer, dm.max_len, dm.strategy, dm.device, int(max_words)
    )
