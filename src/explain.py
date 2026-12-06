"""Phase 4C: word-level occlusion explanations and the robustness run (`python -m src.explain`).

Inference only, through `src.inference`. No training, no `Trainer`, no extra dependencies.

NOTE on what occlusion means: it shows how much each word changes *this model's output on this input*
(`prob_pos` of the full text minus `prob_pos` with that word deleted). It is not a full explanation of
the model, and it is unreliable when a word's effect depends on other words (e.g. "not ... good":
deleting only "not" or only "good" gives two different, partial pictures of one phrase).
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    EXPLAIN_RESULTS_DIR,
    INFER_BATCH_CPU,
    INFER_BATCH_GPU,
    TEST_DONE_MARKER,
    TEST_RESULTS_DIR,
)
from src.data import clean_light
from src.inference import (
    load_baseline,
    load_transformer,
    model_fingerprints,
    predict_baseline,
    predict_transformer,
)

log = logging.getLogger("explain")

MAX_WORDS = 300
EXAMPLE_TYPES = ("TP", "TN", "FP", "FP", "FN", "FN")
PROB_TOLERANCE = 0.01  # full-text prob_pos must match test_predictions.parquet within this


def occlusion_attributions(
    text: str,
    model: Any,
    tokenizer: Any,
    max_len: int,
    strategy: str,
    device: str,
    fp16: bool,
    batch_size: int = 64,
) -> list[tuple[str, float]]:
    """Word-deletion (occlusion) attributions of `text` for the positive class.

    Words are whitespace-separated tokens. `base = prob_pos(text)`; for word i the text with only word i
    removed is scored and `attribution_i = base - prob_pos(without i)`: positive = the word pushes the
    prediction towards positive, negative = towards negative. All variants go through
    `predict_transformer` in batches. Returns `(word, attribution)` in word order.

    Occlusion shows how much each word changes this model's output on this input; it is not a full
    explanation of the model and is unreliable when a word's effect depends on others (e.g.
    "not ... good"). Raises ValueError for empty text or more than 300 words.
    """
    words = text.split()
    if not words:
        raise ValueError("Cannot explain an empty text")
    if len(words) > MAX_WORDS:
        raise ValueError(f"Text has {len(words)} words; occlusion supports at most {MAX_WORDS}")
    variants = [" ".join(words[:i] + words[i + 1 :]) for i in range(len(words))]
    _, probs, _ = predict_transformer(
        model, tokenizer, [text, *variants], max_len, strategy, batch_size, device, fp16
    )
    base = float(probs[0])
    return [(w, base - float(p)) for w, p in zip(words, probs[1:], strict=True)]


def top_words(attributions: list[tuple[str, float]], k: int = 10) -> list[tuple[str, float]]:
    """The k attributions with the largest absolute value, largest first (ties keep word order)."""
    order = sorted(range(len(attributions)), key=lambda i: (-abs(attributions[i][1]), i))
    return [attributions[i] for i in order[:k]]


def select_examples(preds: pd.DataFrame, texts: pd.DataFrame, max_words: int = 150) -> pd.DataFrame:
    """The 6 explanation examples (BERT predictions, reviews with at most `max_words` words).

    Most confident true positive (TP), true negative (TN), the 2 most confident false positives (FP)
    and the 2 most confident false negatives (FN); confidence = distance of `score_bert` from the
    decision side, ties -> lower `review_id`. Columns: example_type, rank, review_id, label, prob_pos,
    n_words, text_clean. `preds` needs review_id, label, score_bert; `texts` needs review_id, text_clean.
    """
    short = texts[["review_id", "text_clean"]].copy()
    short["n_words"] = short["text_clean"].str.split().str.len()
    short = short[short["n_words"] <= max_words]
    df = preds[["review_id", "label", "score_bert"]].merge(short, on="review_id", how="inner")
    df["pred"] = (df["score_bert"] >= 0.5).astype(int)
    df["confidence"] = np.where(df["pred"] == 1, df["score_bert"], 1 - df["score_bert"])
    parts = []
    for etype, label, pred, n in (("TP", 1, 1, 1), ("TN", 0, 0, 1), ("FP", 0, 1, 2), ("FN", 1, 0, 2)):
        sub = df[(df["label"] == label) & (df["pred"] == pred)]
        sub = sub.sort_values(["confidence", "review_id"], ascending=[False, True]).head(n).copy()
        sub["example_type"] = etype
        sub["rank"] = range(1, len(sub) + 1)
        parts.append(sub)
    out = pd.concat(parts, ignore_index=True)
    out = out.rename(columns={"score_bert": "prob_pos"})
    return out[["example_type", "rank", "review_id", "label", "prob_pos", "n_words", "text_clean"]]


# ======================================================================= demo highlights (Phase 5)
_SEGMENT_RE = re.compile(r"(\w+(?:['’]\w+)*)|(\s+)|([^\w\s]+)")
_P_CLIP = 1e-6


def segment_text(text: str) -> list[tuple[str, str]]:
    """Split `text` into `(segment, kind)`; kind is `word`, `space` or `punct`.

    Concatenating the segments gives back `text` exactly. Words match the regex in `_SEGMENT_RE` (letters/digits with inner apostrophes).
    """
    kinds = ("word", "space", "punct")
    out: list[tuple[str, str]] = []
    for m in _SEGMENT_RE.finditer(text):
        out.append((m.group(0), kinds[m.lastindex - 1]))
    if "".join(seg for seg, _ in out) != text:  # cannot happen: the 3 classes cover every character
        raise AssertionError("segment_text lost characters")
    return out


def _logit(p: float) -> float:
    p = min(max(p, _P_CLIP), 1.0 - _P_CLIP)
    return math.log(p / (1.0 - p))


def occlusion_highlights(
    text: str,
    model: Any,
    tokenizer: Any,
    max_len: int,
    strategy: str,
    device: str,
    max_words: int,
    batch_size: int = 32,
) -> list[tuple[str, float | None]]:
    """Per-segment log-odds occlusion scores of `text` (positive = pushes towards positive).

    The user's original text is segmented; variant i is the original with word i removed (all other
    segments kept), then `clean_light`. Score_i = logit(p_base) - logit(p_i), probabilities clipped to
    [1e-6, 1 - 1e-6]; base = `clean_light(text)`. Words get their score, spaces and punctuation `None`.
    Raises ValueError for 0 words or more than `max_words` words. fp16 is off (CPU demo).

    Occlusion shows how much removing each word changes this model's output on this input. It is not a
    full explanation and is unreliable when a word's effect depends on other words (e.g. "not ... good").
    """
    segments = segment_text(text)
    word_idx = [i for i, (_, kind) in enumerate(segments) if kind == "word"]
    if not word_idx:
        raise ValueError("Cannot explain a text without words")
    if len(word_idx) > max_words:
        raise ValueError(f"Text has {len(word_idx)} words; at most {max_words} can be explained")
    parts = [seg for seg, _ in segments]
    variants = [clean_light("".join(parts[:i] + parts[i + 1 :])) for i in word_idx]
    _, probs, _ = predict_transformer(
        model, tokenizer, [clean_light(text), *variants], max_len, strategy, batch_size, device, False
    )
    base = _logit(float(probs[0]))
    scores = {i: base - _logit(float(p)) for i, p in zip(word_idx, probs[1:], strict=True)}
    return [(seg, scores.get(i)) for i, (seg, _) in enumerate(segments)]


def normalise_for_display(highlights: list[tuple[str, float | None]]) -> list[tuple[str, float | None]]:
    """Divide word scores by the largest absolute word score (all 0.0 if that is 0), round to 3 decimals."""
    peak = max((abs(s) for _, s in highlights if s is not None), default=0.0)
    return [
        (seg, None if s is None else (round(s / peak, 3) if peak > 0 else 0.0))
        for seg, s in highlights
    ]


# ======================================================================= figures (read saved files only)
def plot_attributions(items: list[dict], path: Path, k: int = 10) -> Path:
    """6 panels (one per explanation example): top-k words by |attribution|, green = towards positive."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.evaluate import _save, _style

    _style()
    sel = [it for it in items if it["source"] == "test"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, it in zip(axes.ravel(), sel, strict=False):
        top = top_words([(w, sc) for w, sc in it["words_and_scores"]], k)[::-1]
        vals = [1000 * sc for _, sc in top]
        ax.barh(range(len(top)), vals, color=["#2ca02c" if v >= 0 else "#d62728" for v in vals])
        ax.set_yticks(range(len(top)), [w for w, _ in top], fontsize=9)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{it['example_type']} {it['review_id']}\ntrue label {it['label']}, prob_pos {it['prob_pos']:.4f}", fontsize=10)
        ax.set_xlabel("attribution (x 10^-3 prob_pos)", fontsize=9)
    fig.suptitle("BERT occlusion attributions: top 10 words per example (green = pushes towards positive)", fontsize=12)
    fig.tight_layout()
    return _save(fig, path)


def plot_negation_pairs(df: pd.DataFrame, path: Path) -> Path:
    """BERT prob_pos of the original and flipped sentence of each negation pair (dot plot, 0.5 line)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.config import CLASS_COLORS
    from src.evaluate import _save, _style

    _style()
    neg = df[df["set"] == "negation"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for pid, g in neg.groupby("pair_id"):
        orig, flip = g[g["item_id"].str.endswith("orig")].iloc[0], g[g["item_id"].str.endswith("flip")].iloc[0]
        ax.plot([orig["score_bert"], flip["score_bert"]], [pid, pid], color="#999999", lw=1.5, zorder=1)
        ax.scatter(orig["score_bert"], pid, s=70, marker="o", color=CLASS_COLORS[int(orig["label"])], zorder=2)
        ax.scatter(flip["score_bert"], pid, s=70, marker="s", color=CLASS_COLORS[int(flip["label"])], zorder=2)
    ax.axvline(0.5, color="black", ls="--", lw=1)
    pids = [int(i) for i in sorted(neg["pair_id"].unique())]
    ax.set_yticks(pids, [f"pair {i}" for i in pids])
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("BERT prob_pos (dashed line = 0.5 decision threshold)")
    ax.scatter([], [], marker="o", color="#555555", label="original sentence")
    ax.scatter([], [], marker="s", color="#555555", label="flipped sentence")
    ax.scatter([], [], marker="o", color=CLASS_COLORS[1], label="true label positive")
    ax.scatter([], [], marker="o", color=CLASS_COLORS[0], label="true label negative")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=8, frameon=False)
    ax.set_title("BERT on the 8 hand-written negation pairs")
    return _save(fig, path)


# ======================================================================= CLI
def _fingerprint_check() -> dict[str, dict[str, str]]:
    """Rule 1: the models on disk must be exactly the ones scored in 4A."""
    done = json.loads(TEST_DONE_MARKER.read_text(encoding="utf-8"))
    current = model_fingerprints()
    if current != done["model_fingerprints"]:
        raise SystemExit("model_fingerprints() differ from TEST_EVAL_DONE.json - stop and ask")
    return current


def _score_robustness(frame: pd.DataFrame, models: dict[str, tuple], svm: Any, device: str, fp16: bool,
                      batch: int) -> pd.DataFrame:
    out = frame.copy()
    cleaned = [clean_light(t) for t in out["text"]]
    for key, (model, tok, info) in models.items():
        pred, prob, _ = predict_transformer(model, tok, cleaned, info["max_len"], info["strategy"], batch, device, fp16)
        out[f"pred_{key}"], out[f"score_{key}"] = pred, prob
    pred, score = predict_baseline(svm, list(out["text"]))
    out["pred_svm"], out["score_svm"] = pred, score
    return out


def robustness_summary(df: pd.DataFrame, keys: tuple[str, ...] = ("bert", "distilbert", "svm")) -> pd.DataFrame:
    """Long table: accuracy per model and set, and for `negation` the share of pairs with both sentences right."""
    rows = []
    for key in keys:
        ok = df[f"pred_{key}"] == df["label"]
        for s in ("negation", "sarcasm", "out_of_domain"):
            m = df["set"] == s
            rows.append({"set": s, "model": key, "metric": "accuracy", "n_correct": int(ok[m].sum()),
                         "n": int(m.sum()), "value": float(ok[m].mean())})
        neg = df[df["set"] == "negation"].assign(ok=ok)
        both = neg.groupby("pair_id")["ok"].all()
        rows.append({"set": "negation", "model": key, "metric": "pairs_flipped_correctly",
                     "n_correct": int(both.sum()), "n": len(both), "value": float(both.mean())})
    return pd.DataFrame(rows)


def main() -> None:
    import torch

    from src.data import load_splits
    from src.robustness import robustness_frame

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    t0 = time.time()
    _fingerprint_check()
    log.info("fingerprints equal TEST_EVAL_DONE.json")

    use_cuda = torch.cuda.is_available()
    device, fp16 = ("cuda", True) if use_cuda else ("cpu", False)
    batch = INFER_BATCH_GPU if use_cuda else INFER_BATCH_CPU
    log.info("device=%s fp16=%s batch=%d", device, fp16, batch)

    bert = load_transformer("bert", device)
    distil = load_transformer("distilbert", device)
    svm = load_baseline("svm")
    (model, tok, info) = bert

    # test text for the 6 selected reviews only; predictions on them are never used for a metric
    preds = pd.read_parquet(TEST_RESULTS_DIR / "test_predictions.parquet")
    texts = load_splits(("test",))["test"][["review_id", "text_clean"]]
    examples = select_examples(preds, texts)
    saved = preds.set_index("review_id")["score_bert"]
    items: list[dict] = []
    for r in examples.itertuples():
        _, p, _ = predict_transformer(model, tok, [r.text_clean], info["max_len"], info["strategy"], batch, device, fp16)
        if abs(float(p[0]) - float(saved[r.review_id])) > PROB_TOLERANCE:
            raise SystemExit(f"{r.review_id}: prob_pos {p[0]:.4f} != saved {saved[r.review_id]:.4f} - stop and ask")
        attr = occlusion_attributions(r.text_clean, model, tok, info["max_len"], info["strategy"], device, fp16, batch)
        items.append({"source": "test", "review_id": r.review_id, "example_type": r.example_type, "rank": int(r.rank),
                      "label": int(r.label), "prob_pos": float(p[0]), "saved_prob_pos": float(saved[r.review_id]),
                      "words_and_scores": [[w, s] for w, s in attr]})
        log.info("explained %s (%s, %d words)", r.review_id, r.example_type, len(attr))

    frame = robustness_frame()
    for r in frame[frame["set"] == "negation"].itertuples():
        text = clean_light(r.text)
        _, p, _ = predict_transformer(model, tok, [text], info["max_len"], info["strategy"], batch, device, fp16)
        attr = occlusion_attributions(text, model, tok, info["max_len"], info["strategy"], device, fp16, batch)
        items.append({"source": "negation", "item_id": r.item_id, "example_type": "negation", "label": int(r.label),
                      "prob_pos": float(p[0]), "words_and_scores": [[w, s] for w, s in attr]})

    scored = _score_robustness(frame, {"bert": bert, "distilbert": distil}, svm, device, fp16, batch)
    summary = robustness_summary(scored)

    EXPLAIN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(EXPLAIN_RESULTS_DIR / "attributions.json", "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
        f.write("\n")
    scored.to_csv(EXPLAIN_RESULTS_DIR / "robustness_predictions.csv", index=False, encoding="utf-8")
    summary.to_csv(EXPLAIN_RESULTS_DIR / "robustness_summary.csv", index=False, encoding="utf-8")
    log.info("wrote %s", Path(EXPLAIN_RESULTS_DIR))
    log.info("device=%s total run time %.1f s", device, time.time() - t0)


if __name__ == "__main__":
    main()


def occlusion_with_scorer(
    text: str, scorer: Any, max_words: int
) -> list[tuple[str, float | None]]:
    """Word-deletion occlusion for any model: `scorer(list_of_texts) -> array of scores` (higher = more positive).

    Same segmentation and output format as `occlusion_highlights`, but variants are passed to `scorer`
    unchanged (the scorer does its own cleaning). Score_i = score(base) - score(variant i).
    Raises ValueError for 0 words or more than `max_words` words.
    """
    segments = segment_text(text)
    word_idx = [i for i, (_, kind) in enumerate(segments) if kind == "word"]
    if not word_idx:
        raise ValueError("Cannot explain a text without words")
    if len(word_idx) > max_words:
        raise ValueError(f"Text has {len(word_idx)} words; at most {max_words} can be explained")
    parts = [seg for seg, _ in segments]
    variants = ["".join(parts[:i] + parts[i + 1 :]) for i in word_idx]
    s = [float(x) for x in scorer([text, *variants])]
    scores = {i: s[0] - v for i, v in zip(word_idx, s[1:], strict=True)}
    return [(seg, scores.get(i)) for i, (seg, _) in enumerate(segments)]
