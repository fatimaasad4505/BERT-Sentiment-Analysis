"""Data pipeline: load IMDb, clean, dedupe, split, persist, and describe the result.

`src.config` is imported first so the HF env var is set before huggingface_hub loads;
`datasets`/`transformers` are imported lazily for the same reason (and to keep unit tests offline).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.config import (
    DATASET_NAME,
    PROCESSED_DIR,
    RESULTS_DIR,
    SEED,
    VAL_FRACTION,
    ensure_dirs,
)

if TYPE_CHECKING:
    import datasets

COLUMNS = ["review_id", "text", "text_clean", "label"]
EXPECTED_ROWS = 25_000
MANIFEST_NAME = "split_manifest.json"

NEGATIONS: frozenset[str] = frozenset(
    {"no", "not", "nor", "never", "none", "nothing", "nobody", "nowhere", "neither", "cannot"}
)
# Tokens left behind when apostrophes become spaces ("you've" -> "you ve"); dropped in clean_classical.
CONTRACTION_FRAGMENTS: frozenset[str] = frozenset({"ve", "re", "ll"})


@lru_cache(maxsize=1)
def _classical_stop_words() -> frozenset[str]:
    """sklearn's English stop words minus negations (sklearn is imported lazily: the CPU demo
    path must not import it)."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return frozenset(ENGLISH_STOP_WORDS) - NEGATIONS


def __getattr__(name: str):  # `from src.data import CLASSICAL_STOP_WORDS` keeps working
    if name == "CLASSICAL_STOP_WORDS":
        return _classical_stop_words()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_BR_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")


# --------------------------------------------------------------------------- loading
def load_imdb() -> datasets.DatasetDict:
    """Load only the `train` and `test` splits of stanfordnlp/imdb (never `unsupervised`)."""
    from datasets import DatasetDict, load_dataset

    train, test = load_dataset(DATASET_NAME, split=["train", "test"])
    return DatasetDict(train=train, test=test)


def _validate_schema(ds: datasets.DatasetDict) -> None:
    """Raise ValueError if the HF dataset is not the expected shape. Writes nothing."""
    if set(ds.keys()) != {"train", "test"}:
        raise ValueError(f"Expected splits {{'train','test'}}, found {sorted(ds.keys())}")
    for name, split in ds.items():
        if sorted(split.column_names) != ["label", "text"]:
            raise ValueError(
                f"Split '{name}': expected columns ['label','text'], found {split.column_names}"
            )
        if len(split) != EXPECTED_ROWS:
            raise ValueError(f"Split '{name}': expected {EXPECTED_ROWS} rows, found {len(split)}")
        labels = set(split.unique("label"))
        if not labels <= {0, 1}:
            raise ValueError(f"Split '{name}': expected labels within {{0,1}}, found {labels}")


# --------------------------------------------------------------------------- cleaning
def clean_light(text: str) -> str:
    """Normalise HTML line breaks and whitespace only (casing/punctuation preserved)."""
    text = html.unescape(text)
    text = _BR_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def clean_classical(text: str) -> str:
    """Aggressive cleaning for TF-IDF baselines. Negations are always kept.

    After non-letters become spaces, single-letter tokens and CONTRACTION_FRAGMENTS (ve/re/ll) are
    dropped, so "film's" -> "film" rather than "film s". Negations survive every filter.
    """
    text = clean_light(text).lower()
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("won't", "will not").replace("can't", "cannot")
    text = text.replace("shan't", "shall not").replace("n't", " not")
    text = _NON_ALPHA_RE.sub(" ", text)
    stop_words = _classical_stop_words()
    tokens = [
        t
        for t in text.split()
        if t in NEGATIONS
        or (len(t) > 1 and t not in CONTRACTION_FRAGMENTS and t not in stop_words)
    ]
    return " ".join(tokens)


def dedupe_key(text: str) -> str:
    """Key used to detect exact duplicates: light-cleaned, lowercased text."""
    return clean_light(text).lower()


# --------------------------------------------------------------------------- pure helpers
def dedupe_train(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop duplicates from a train frame (columns: review_id, text, label).

    Groups with conflicting labels are dropped entirely; otherwise the first occurrence
    (lowest review_id) is kept. Returns (deduped_df, stats) with disjoint drop counts.
    """
    df = df.sort_values("review_id", kind="stable").copy()
    df["_key"] = df["text"].map(dedupe_key)
    n_labels = df.groupby("_key")["label"].transform("nunique")
    conflict = n_labels > 1
    conflict_groups = int(df.loc[conflict, "_key"].nunique())
    conflict_rows = int(conflict.sum())
    rest = df.loc[~conflict]
    kept = rest.drop_duplicates("_key", keep="first")
    stats = {
        "train_conflict_groups": conflict_groups,
        "train_conflict_rows_dropped": conflict_rows,
        "train_duplicate_rows_dropped": int(len(rest) - len(kept)),
    }
    stats["train_total_rows_dropped"] = (
        stats["train_conflict_rows_dropped"] + stats["train_duplicate_rows_dropped"]
    )
    return kept.drop(columns="_key").reset_index(drop=True), stats


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["review_id", "text", "label"]].copy()
    out["text_clean"] = out["text"].map(clean_light)
    out["label"] = out["label"].astype("int64")
    return out[COLUMNS].sort_values("review_id").reset_index(drop=True)


def split_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = SEED,
    val_fraction: float = VAL_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Dedupe train, carve a stratified val set, and add `text_clean`. Test is never altered."""
    from sklearn.model_selection import train_test_split

    deduped, stats = dedupe_train(train_df)

    test_keys = test_df["text"].map(dedupe_key)
    stats["test_duplicate_rows"] = int(len(test_keys) - test_keys.nunique())
    train_keys = set(deduped["text"].map(dedupe_key))
    stats["train_test_overlap_rows"] = int(test_keys.isin(train_keys).sum())

    tr, va = train_test_split(
        deduped, test_size=val_fraction, stratify=deduped["label"], random_state=seed
    )
    return _finalize(tr), _finalize(va), _finalize(test_df), stats


# --------------------------------------------------------------------------- pipeline
def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _label_counts(df: pd.DataFrame) -> dict[str, int]:
    return {str(k): int(v) for k, v in sorted(df["label"].value_counts().items())}


def _to_frame(split, prefix: str) -> pd.DataFrame:
    df = split.to_pandas()[["text", "label"]]
    df.insert(0, "review_id", [f"{prefix}_{i:05d}" for i in range(len(df))])
    return df


def build_splits(force: bool = False) -> dict:
    """Build train/val/test parquet files plus a manifest. Idempotent unless `force`."""
    manifest_path = PROCESSED_DIR / MANIFEST_NAME
    if manifest_path.exists() and not force:
        print(f"Manifest exists at {manifest_path}; skipping build (use --force to rebuild).")
        with open(manifest_path, encoding="utf-8") as f:
            return json.load(f)

    import datasets
    import transformers

    random.seed(SEED)
    np.random.seed(SEED)

    ds = load_imdb()
    _validate_schema(ds)

    train_df = _to_frame(ds["train"], "train")
    test_df = _to_frame(ds["test"], "test")
    train, val, test, stats = split_frames(train_df, test_df)

    ensure_dirs()
    frames = {"train": train, "val": val, "test": test}
    hashes: dict[str, str] = {}
    for name, df in frames.items():
        path = PROCESSED_DIR / f"{name}.parquet"
        df.to_parquet(path, index=False)
        hashes[name] = _sha256(path)

    manifest = {
        "seed": SEED,
        "dataset_name": DATASET_NAME,
        "val_fraction": VAL_FRACTION,
        "rows": {k: len(v) for k, v in frames.items()},
        "label_counts": {k: _label_counts(v) for k, v in frames.items()},
        "dedupe": stats,
        "datasets_version": datasets.__version__,
        "transformers_version": transformers.__version__,
        "hf_fingerprints": {"train": ds["train"]._fingerprint, "test": ds["test"]._fingerprint},
        "sha256": hashes,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    for path in (manifest_path, RESULTS_DIR / "data_split_manifest.json"):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return manifest


def load_splits(splits: Sequence[str] = ("train", "val", "test")) -> dict[str, pd.DataFrame]:
    """Read the named processed parquet splits (default: all three).

    Only the requested splits are read from disk. Raises ValueError for unknown names.
    """
    if isinstance(splits, str):
        splits = (splits,)
    unknown = [n for n in splits if n not in ("train", "val", "test")]
    if unknown:
        raise ValueError(f"Unknown split name(s) {unknown}; expected any of train/val/test")
    out: dict[str, pd.DataFrame] = {}
    for name in splits:
        path = PROCESSED_DIR / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python -m src.data` first.")
        out[name] = pd.read_parquet(path)
    return out


def make_debug_subset(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Stratified sample of `n` rows (proportional per label, largest-remainder rounding)."""
    if n > len(df):
        raise ValueError(f"n={n} exceeds number of rows ({len(df)})")
    counts = df["label"].value_counts()
    exact = counts / len(df) * n
    alloc = exact.astype(int)
    remainder = n - alloc.sum()
    order = (exact - alloc).sort_values(ascending=False).index
    for label in order[:remainder]:
        alloc[label] += 1
    parts = [df[df["label"] == lab].sample(int(k), random_state=seed) for lab, k in alloc.items()]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


# --------------------------------------------------------------------------- CLI
def _summary(m: dict) -> str:
    d = m["dedupe"]
    lines = [f"Split manifest (seed={m['seed']}, created {m['created_at']})"]
    for k, n in m["rows"].items():
        lines.append(f"  {k:<5} {n:>6} rows  labels={m['label_counts'][k]}")
    lines += [
        (
            f"  train: {d['train_duplicate_rows_dropped']} duplicate rows dropped, "
            f"{d['train_conflict_groups']} conflicting groups "
            f"({d['train_conflict_rows_dropped']} rows dropped), "
            f"{d['train_total_rows_dropped']} total dropped"
        ),
        f"  test: {d['test_duplicate_rows']} duplicate rows (kept)",
        f"  train-test overlap: {d['train_test_overlap_rows']} test rows (kept)",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build IMDb train/val/test splits.")
    parser.add_argument("--force", action="store_true", help="rebuild even if manifest exists")
    args = parser.parse_args()
    ensure_dirs()
    print(_summary(build_splits(force=args.force)))


if __name__ == "__main__":
    main()
