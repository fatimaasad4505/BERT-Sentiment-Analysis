"""Tokenisation for BERT-style models: head / head+tail truncation to a fixed max length."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.config import HF_MODEL_NAMES, TRUNCATION_STRATEGIES

if TYPE_CHECKING:
    from datasets import Dataset, DatasetDict

_CHUNK = 1000


def truncate_ids(ids: list[int], max_len: int, strategy: str) -> list[int]:
    """Truncate token ids (WITHOUT special tokens) so that ids + [CLS] + [SEP] fit `max_len`.

    head:      first `max_len - 2` tokens.
    head_tail: first `max_len // 4` tokens + last `max_len - 2 - max_len // 4` tokens.
    """
    if strategy not in TRUNCATION_STRATEGIES:
        raise ValueError(f"Unknown truncation strategy {strategy!r}; expected {TRUNCATION_STRATEGIES}")
    if max_len < 8:
        raise ValueError(f"max_len must be >= 8, got {max_len}")
    budget = max_len - 2
    if len(ids) <= budget:
        return ids
    if strategy == "head":
        return ids[:budget]
    head_n = max_len // 4
    tail_n = budget - head_n
    return ids[:head_n] + ids[-tail_n:]


def encode_texts(
    texts: Sequence[str], tokenizer: Any, max_len: int, strategy: str
) -> dict[str, list]:
    """Tokenise without special tokens or truncation, truncate by `strategy`, add special tokens."""
    texts = list(texts)
    # The full-length encode triggers a harmless "longer than max length" warning; silence it
    # (results are unaffected, we truncate ourselves right below).
    tok_logger = logging.getLogger("transformers.tokenization_utils_base")
    old_level = tok_logger.level
    tok_logger.setLevel(logging.ERROR)
    try:
        raw = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    finally:
        tok_logger.setLevel(old_level)

    # transformers v5 dropped `build_inputs_with_special_tokens`; BERT and DistilBERT both use the
    # single-sequence template [CLS] ids [SEP], so build it explicitly (guarded by this assert).
    if tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("Expected a [CLS] ... [SEP] single-sequence template")
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    input_ids: list[list[int]] = []
    n_tokens: list[int] = []
    for ids in raw:
        n_tokens.append(len(ids) + 2)
        input_ids.append([cls_id, *truncate_ids(list(ids), max_len, strategy), sep_id])
    out: dict[str, list] = {
        "input_ids": input_ids,
        "attention_mask": [[1] * len(x) for x in input_ids],
    }
    if "token_type_ids" in tokenizer.model_input_names:
        out["token_type_ids"] = [[0] * len(x) for x in input_ids]
    out["n_tokens"] = n_tokens
    return out


def load_pretrained(cls: Any, name: str, **kwargs: Any) -> Any:
    """`cls.from_pretrained(name)`, preferring the local HF cache (no network, no rate limits);
    falls back to downloading only if the files are not cached yet."""
    try:
        return cls.from_pretrained(name, local_files_only=True, **kwargs)
    except OSError:
        return cls.from_pretrained(name, **kwargs)


def _to_dataset(df: pd.DataFrame) -> Dataset:
    from datasets import Dataset

    d = df[["review_id", "text_clean", "label"]].rename(columns={"label": "labels"})
    return Dataset.from_pandas(d.reset_index(drop=True), preserve_index=False)


def build_datasets(
    model_key: str,
    max_len: int,
    strategy: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> tuple[DatasetDict, Any]:
    """Tokenise train/val `text_clean` for `model_key`. Returns (DatasetDict, tokenizer)."""
    from datasets import DatasetDict
    from transformers import AutoTokenizer

    tokenizer = load_pretrained(AutoTokenizer, HF_MODEL_NAMES[model_key], use_fast=True)
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id

    def _tok(batch: dict[str, list]) -> dict[str, list]:
        return encode_texts(batch["text_clean"], tokenizer, max_len, strategy)

    ds = DatasetDict({"train": _to_dataset(train_df), "val": _to_dataset(val_df)})
    ds = ds.map(_tok, batched=True, batch_size=_CHUNK, num_proc=None, remove_columns=["text_clean"])

    for name, part in ds.items():
        for rid, ids in zip(part["review_id"], part["input_ids"]):
            if len(ids) > max_len or ids[0] != cls_id or ids[-1] != sep_id:
                raise ValueError(
                    f"Bad encoding in {name} split for {rid}: len={len(ids)}, "
                    f"first={ids[0]}, last={ids[-1]}"
                )
    return ds, tokenizer
