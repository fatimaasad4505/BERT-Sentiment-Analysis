"""Unit tests (offline, synthetic data) plus one slow integration test."""

import json

import pandas as pd
import pytest

from src.config import PROCESSED_DIR, RESULTS_DIR
from src.data import (
    COLUMNS,
    NEGATIONS,
    clean_classical,
    clean_light,
    dedupe_key,
    dedupe_train,
    make_debug_subset,
    split_frames,
)


def _frame(texts, labels, prefix="train"):
    return pd.DataFrame(
        {"review_id": [f"{prefix}_{i:05d}" for i in range(len(texts))], "text": texts,
         "label": labels}
    )


def _big_frame(n=1000, prefix="train"):
    texts = [f"unique review number {i} with some words" for i in range(n)]
    labels = [i % 2 for i in range(n)]
    return _frame(texts, labels, prefix)


# ------------------------------------------------------------------ clean_light
def test_clean_light_removes_br_variants():
    assert clean_light("a<br />b<br/>c<BR>d") == "a b c d"


def test_clean_light_unescapes_and_collapses():
    assert clean_light("  Tom &amp;   Jerry \n\t rock ") == "Tom & Jerry rock"


def test_clean_light_preserves_case_and_punctuation():
    assert clean_light("Great!!") == "Great!!"


# ------------------------------------------------------------------ clean_classical
def test_clean_classical_contractions_keep_not():
    assert "not" in clean_classical("I didn't like it").split()
    assert "not" in clean_classical("It won't work").split()


def test_clean_classical_keeps_not_good():
    assert clean_classical("not good").split() == ["not", "good"]


def test_clean_classical_strips_punctuation_and_digits():
    assert clean_classical("Wow!!! 10/10, great.") == "wow great"


def test_clean_classical_keeps_all_negations():
    out = clean_classical(" ".join(sorted(NEGATIONS))).split()
    assert set(out) == set(NEGATIONS)


def test_clean_classical_cannot_and_shant():
    assert "cannot" in clean_classical("I can't go").split()
    assert "not" in clean_classical("I shan't go").split()

def test_clean_classical_drops_possessive_s():
    assert "s" not in clean_classical("The film's ending").split()


def test_clean_classical_drops_single_letters():
    toks = clean_classical("I'm sure it's fine").split()
    assert not {"i", "m", "s"} & set(toks)
    assert "sure" in toks


def test_clean_classical_drops_contraction_fragments():
    toks = clean_classical("You've seen it, we'll see, they're here").split()
    assert not {"ve", "ll", "re"} & set(toks)
    assert "seen" in toks


def test_clean_classical_keeps_no_and_not():
    toks = clean_classical("No, I didn't").split()
    assert "no" in toks and "not" in toks



# ------------------------------------------------------------------ dedupe
def test_dedupe_same_label_keeps_one():
    df = _frame(["Good film", "Good film", "other"], [1, 1, 0])
    out, stats = dedupe_train(df)
    assert len(out) == 2
    assert "train_00000" in set(out["review_id"])
    assert stats["train_duplicate_rows_dropped"] == 1
    assert stats["train_conflict_rows_dropped"] == 0


def test_dedupe_conflicting_labels_drop_all():
    df = _frame(["Same text", "Same text", "Same text", "other"], [1, 0, 1, 0])
    out, stats = dedupe_train(df)
    assert list(out["text"]) == ["other"]
    assert stats["train_conflict_groups"] == 1
    assert stats["train_conflict_rows_dropped"] == 3
    assert stats["train_duplicate_rows_dropped"] == 0
    assert stats["train_total_rows_dropped"] == 3


def test_dedupe_variants_are_duplicates():
    df = _frame(["Hello world", "hello   world", "Hello<br />world", "HELLO WORLD"], [1] * 4)
    out, _ = dedupe_train(df)
    assert len(out) == 1
    assert dedupe_key("Hello<br />world") == dedupe_key("HELLO  WORLD")


# ------------------------------------------------------------------ split
def test_split_disjoint_and_no_key_leak():
    train, val, _, _ = split_frames(_big_frame(), _big_frame(200, "test"))
    assert set(train["review_id"]).isdisjoint(val["review_id"])
    assert set(train["text"].map(dedupe_key)).isdisjoint(val["text"].map(dedupe_key))


def test_split_stratified_ratio():
    df = _big_frame()
    train, val, _, _ = split_frames(df, _big_frame(200, "test"))
    base = df["label"].mean()
    assert abs(train["label"].mean() - base) <= 0.01
    assert abs(val["label"].mean() - base) <= 0.01
    assert len(val) == 100


def test_split_deterministic():
    a = split_frames(_big_frame(), _big_frame(200, "test"))
    b = split_frames(_big_frame(), _big_frame(200, "test"))
    assert list(a[0]["review_id"]) == list(b[0]["review_id"])
    assert list(a[1]["review_id"]) == list(b[1]["review_id"])


def test_split_test_rows_never_removed_and_counted():
    test_df = _frame(["dup", "dup", "overlap text", "x"], [1, 1, 0, 0], "test")
    train_df = _big_frame()
    train_df.loc[0, "text"] = "Overlap  Text"
    _, _, test, stats = split_frames(train_df, test_df)
    assert len(test) == 4
    assert stats["test_duplicate_rows"] == 1
    assert stats["train_test_overlap_rows"] == 1


def test_split_output_schema():
    train, val, test, _ = split_frames(_big_frame(), _big_frame(200, "test"))
    for df in (train, val, test):
        assert list(df.columns) == COLUMNS
        assert str(df["label"].dtype) == "int64"
        assert df["review_id"].is_monotonic_increasing


# ------------------------------------------------------------------ debug subset
def test_debug_subset_size_stratified_and_error():
    df = _big_frame()
    sub = make_debug_subset(df, 101)
    assert len(sub) == 101
    assert abs(sub["label"].mean() - 0.5) < 0.02
    assert len(make_debug_subset(df, len(df))) == len(df)
    with pytest.raises(ValueError):
        make_debug_subset(df, len(df) + 1)


# ------------------------------------------------------------------ integration
@pytest.mark.slow
def test_processed_files_match_manifest():
    paths = {n: PROCESSED_DIR / f"{n}.parquet" for n in ("train", "val", "test")}
    manifest_path = PROCESSED_DIR / "split_manifest.json"
    if not all(p.exists() for p in paths.values()) or not manifest_path.exists():
        pytest.skip("processed parquet files not built")
    import hashlib

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    frames = {n: pd.read_parquet(p) for n, p in paths.items()}
    for df in frames.values():
        assert list(df.columns) == COLUMNS
    assert len(frames["test"]) == 25_000
    dropped = manifest["dedupe"]["train_total_rows_dropped"]
    assert len(frames["train"]) + len(frames["val"]) == 25_000 - dropped
    for name, path in paths.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"][name]
    with open(RESULTS_DIR / "data_split_manifest.json", encoding="utf-8") as f:
        assert json.load(f) == manifest
