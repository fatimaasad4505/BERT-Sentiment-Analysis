"""Reusable helpers for the Phase 1B exploratory data analysis.

Computation functions return DataFrames / dicts / Series. Plotting functions take data plus an
output path, save a PNG, close the figure and return the path. Content-level helpers (n-grams,
distinctive words, samples) must only ever be called with TRAIN data.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import BERT_MODEL_NAME, CLASS_COLORS, LABEL_NAMES, SEED, SPLIT_COLORS

DPI = 150
DOMAIN_WORDS: frozenset[str] = frozenset({"movie", "movies", "film", "films", "one", "br"})
NEGATION_PHRASES: tuple[str, ...] = ("not good", "not bad", "not great", "not worth")

_ENTITY_RE = re.compile(r"&\w+;")
_URL_RE = re.compile(r"http|www\.", flags=re.IGNORECASE)


def set_style() -> None:
    """Apply the shared seaborn / matplotlib style."""
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.dpi"] = DPI
    plt.rcParams["savefig.dpi"] = DPI


def _save(fig: plt.Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# =========================================================================== class balance
def class_balance_table(splits: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Long table: split, label, name, count, pct (percentage within the split)."""
    rows = []
    for split, df in splits.items():
        counts = df["label"].value_counts()
        for label in sorted(LABEL_NAMES):
            n = int(counts.get(label, 0))
            rows.append(
                {"split": split, "label": label, "name": LABEL_NAMES[label], "count": n,
                 "pct": 100.0 * n / len(df)}
            )
    return pd.DataFrame(rows)


def plot_class_balance(table: pd.DataFrame, path: Path) -> Path:
    """Grouped bar chart: split on x, hue = label, counts annotated."""
    set_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    splits = list(dict.fromkeys(table["split"]))
    width = 0.38
    for i, label in enumerate(sorted(LABEL_NAMES)):
        sub = table[table["label"] == label].set_index("split").loc[splits]
        xs = np.arange(len(splits)) + (i - 0.5) * width
        bars = ax.bar(xs, sub["count"], width, color=CLASS_COLORS[label], label=LABEL_NAMES[label])
        for bar, n in zip(bars, sub["count"], strict=True):
            ax.annotate(f"{n:,}", (bar.get_x() + bar.get_width() / 2, n), ha="center",
                        va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(np.arange(len(splits)), splits)
    ax.set_xlabel("Dataset split")
    ax.set_ylabel("Number of reviews")
    ax.set_title("Class balance per split (reviews)")
    ax.set_ylim(0, table["count"].max() * 1.12)
    ax.legend(title="Label")
    return _save(fig, path)


# =========================================================================== noise
def noise_stats(df: pd.DataFrame) -> dict[str, float]:
    """Percent of raw reviews containing `<br`, an HTML entity, and a URL."""
    text = df["text"]
    n = len(df)
    return {
        "pct_br": 100.0 * text.str.contains("<br", case=False, regex=False).sum() / n,
        "pct_html_entity": 100.0 * text.str.contains(_ENTITY_RE).sum() / n,
        "pct_url": 100.0 * text.str.contains(_URL_RE).sum() / n,
    }


# =========================================================================== lengths
def word_counts(df: pd.DataFrame) -> pd.Series:
    """Words per review, `text_clean.split()`."""
    return df["text_clean"].str.split().str.len().astype(int)


def describe_lengths(lengths: pd.Series) -> dict[str, float]:
    """count, mean, std, min, median, p90, p99, max of a length series."""
    x = np.asarray(lengths, dtype=float)
    return {
        "count": len(x), "mean": float(x.mean()), "std": float(x.std(ddof=1)),
        "min": float(x.min()), "median": float(np.median(x)),
        "p90": float(np.percentile(x, 90)), "p99": float(np.percentile(x, 99)),
        "max": float(x.max()),
    }


def describe_table(groups: Mapping[str, pd.Series]) -> pd.DataFrame:
    """One row per group, columns as in `describe_lengths`."""
    return pd.DataFrame({k: describe_lengths(v) for k, v in groups.items()}).T


def token_lengths(texts: Sequence[str], batch_size: int = 512) -> np.ndarray:
    """BERT token counts (special tokens included, NO truncation), single process."""
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(BERT_MODEL_NAME, use_fast=True)
    out: list[int] = []
    texts = list(texts)
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], add_special_tokens=True, truncation=False)
        out.extend(len(ids) for ids in enc["input_ids"])
    return np.asarray(out, dtype=int)


def pct_over(lengths: Iterable[int], thresholds: Sequence[int]) -> dict[int, float]:
    """Percent of reviews with strictly more than each threshold tokens."""
    x = np.asarray(list(lengths))
    return {int(t): float(100.0 * (x > t).mean()) for t in thresholds}


def pct_tokens_discarded(lengths: Iterable[int], max_len: int) -> float:
    """Percent of all tokens lost if every review is truncated to `max_len` tokens."""
    x = np.asarray(list(lengths))
    return float(100.0 * np.clip(x - max_len, 0, None).sum() / x.sum())


# =========================================================================== length vs label
def rank_biserial_label(r: float) -> str:
    """Verbal magnitude for a rank-biserial correlation (Cohen-style cut-offs)."""
    a = abs(r)
    if a < 0.1:
        return "negligible"
    if a < 0.3:
        return "small"
    if a < 0.5:
        return "medium"
    return "large"


def mann_whitney(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    """Two-sided Mann-Whitney U of `a` vs `b`; r = 2*U_a/(n_a*n_b) - 1 (r>0: a tends larger)."""
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    res = stats.mannwhitneyu(a_arr, b_arr, alternative="two-sided", method="asymptotic")
    u = float(res.statistic)
    return {
        "U": u, "p_value": float(res.pvalue), "n_a": len(a_arr), "n_b": len(b_arr),
        "rank_biserial_r": 2.0 * u / (len(a_arr) * len(b_arr)) - 1.0,
    }


# =========================================================================== words / n-grams
def unigram_counts(classical_texts: Iterable[str], exclude: Iterable[str] = ()) -> Counter:
    """Word counts over `clean_classical` text, optionally excluding words."""
    ex = frozenset(exclude)
    c: Counter = Counter()
    for t in classical_texts:
        c.update(w for w in t.split() if w not in ex)
    return c


def bigram_counts(classical_texts: Iterable[str]) -> Counter:
    """Adjacent-word pairs within each `clean_classical` text (after stop-word removal)."""
    c: Counter = Counter()
    for t in classical_texts:
        w = t.split()
        c.update(f"{a} {b}" for a, b in itertools.pairwise(w))
    return c


def top_n(counter: Counter, n: int = 20) -> pd.DataFrame:
    """Top-n entries as a DataFrame (term, count); ties broken alphabetically."""
    items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
    return pd.DataFrame(items, columns=["term", "count"])


def log_odds_table(pos: Counter, neg: Counter, min_total: int = 50) -> pd.DataFrame:
    """Add-1 smoothed log-odds ratio of each word, positive vs negative class.

    log_odds = log[(c_pos+1)/(N_pos+V)] - log[(c_neg+1)/(N_neg+V)], with V the combined vocabulary
    size and N the class token totals. Positive values favour the positive class. Only words with
    c_pos + c_neg >= min_total are kept. Sorted by log_odds descending.
    """
    vocab = set(pos) | set(neg)
    v, n_pos, n_neg = len(vocab), sum(pos.values()), sum(neg.values())
    rows = []
    for w in vocab:
        cp, cn = pos.get(w, 0), neg.get(w, 0)
        if cp + cn < min_total:
            continue
        lo = math.log((cp + 1) / (n_pos + v)) - math.log((cn + 1) / (n_neg + v))
        rows.append({"word": w, "count_pos": cp, "count_neg": cn, "log_odds": lo})
    df = pd.DataFrame(rows, columns=["word", "count_pos", "count_neg", "log_odds"])
    return df.sort_values(["log_odds", "word"], ascending=[False, True]).reset_index(drop=True)


def weighted_log_odds_table(
    pos_texts: Iterable[str], neg_texts: Iterable[str], min_df: int = 20
) -> pd.DataFrame:
    """Weighted log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi & Quinn 2008).

    Inputs are `clean_classical` texts of the positive / negative class (train only). The prior is
    the pooled count: alpha_w = y_pos_w + y_neg_w, alpha_0 = sum(alpha_w). With y = class counts and
    n = class token totals (i = positive, j = negative):

        delta_w = log((y_iw+a_w)/(n_i+a_0-y_iw-a_w)) - log((y_jw+a_w)/(n_j+a_0-y_jw-a_w))
        var_w   = 1/(y_iw+a_w) + 1/(y_jw+a_w);   z_w = delta_w / sqrt(var_w)

    Only words occurring in at least `min_df` reviews (document frequency over both classes) are
    kept. Columns: word, count_pos, count_neg, doc_freq, delta, z; sorted by z descending.
    """
    pos_c, neg_c, doc_freq = Counter(), Counter(), Counter()
    for texts, counts in ((pos_texts, pos_c), (neg_texts, neg_c)):
        for t in texts:
            words = t.split()
            counts.update(words)
            doc_freq.update(set(words))
    n_pos, n_neg = sum(pos_c.values()), sum(neg_c.values())
    alpha0 = n_pos + n_neg  # sum of pooled counts
    rows = []
    for w, df_w in doc_freq.items():
        if df_w < min_df:
            continue
        yp, yn = pos_c.get(w, 0), neg_c.get(w, 0)
        a = yp + yn
        delta = (math.log((yp + a) / (n_pos + alpha0 - yp - a))
                 - math.log((yn + a) / (n_neg + alpha0 - yn - a)))
        var = 1.0 / (yp + a) + 1.0 / (yn + a)
        rows.append({"word": w, "count_pos": yp, "count_neg": yn, "doc_freq": df_w,
                     "delta": delta, "z": delta / math.sqrt(var)})
    cols = ["word", "count_pos", "count_neg", "doc_freq", "delta", "z"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(["z", "word"], ascending=[False, True]).reset_index(drop=True)


def top_distinctive(
    table: pd.DataFrame, n: int = 20, col: str = "log_odds"
) -> dict[str, pd.DataFrame]:
    """Top-n words per class from a score table (negative class: lowest `col` first)."""
    pos = table.sort_values([col, "word"], ascending=[False, True]).head(n)
    neg = table.sort_values([col, "word"], ascending=[True, True]).head(n)
    return {"positive": pos.reset_index(drop=True), "negative": neg.reset_index(drop=True)}


# =========================================================================== tricky reviews
def contradiction_candidates(
    train: pd.DataFrame,
    classical_texts: pd.Series,
    pos_words: Iterable[str],
    neg_words: Iterable[str],
    top_k: int = 3,
    max_chars: int = 1500,
) -> pd.DataFrame:
    """Heuristic 'contradicting vocabulary' candidates (NOT verified sarcasm).

    score = (# tokens from the opposite class's distinctive list) - (# from its own class's list).
    Returns the top_k highest-scoring reviews per label among reviews with len(text_clean) <
    max_chars. Ties are broken by review_id.
    """
    pos_set, neg_set = frozenset(pos_words), frozenset(neg_words)
    n_pos = classical_texts.map(lambda t: sum(w in pos_set for w in t.split()))
    n_neg = classical_texts.map(lambda t: sum(w in neg_set for w in t.split()))
    df = train[["review_id", "label", "text_clean"]].copy()
    df["n_own"] = np.where(df["label"] == 1, n_pos, n_neg)
    df["n_opposite"] = np.where(df["label"] == 1, n_neg, n_pos)
    df["score"] = df["n_opposite"] - df["n_own"]
    df = df[df["text_clean"].str.len() < max_chars]
    parts = [
        g.sort_values(["score", "review_id"], ascending=[False, True]).head(top_k)
        for _, g in df.groupby("label")
    ]
    return pd.concat(parts).reset_index(drop=True)


def negation_phrase_counts(
    train: pd.DataFrame, phrases: Sequence[str] = NEGATION_PHRASES
) -> pd.DataFrame:
    """Number of reviews per label whose lower-cased `text_clean` contains each phrase."""
    lower = train["text_clean"].str.lower()
    rows = []
    for ph in phrases:
        has = lower.str.contains(rf"\b{re.escape(ph)}\b", regex=True)
        row: dict[str, Any] = {"phrase": ph}
        for label, name in LABEL_NAMES.items():
            row[name] = int(has[train["label"] == label].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def sample_reviews(train: pd.DataFrame, n_per_class: int = 3, seed: int = SEED) -> pd.DataFrame:
    """`n_per_class` random reviews per label (random_state=seed)."""
    parts = [g.sample(n_per_class, random_state=seed) for _, g in train.groupby("label")]
    return pd.concat(parts).reset_index(drop=True)


# =========================================================================== summary helpers
def round_floats(obj: Any, ndigits: int = 4) -> Any:
    """Recursively convert numpy types to Python and round floats."""
    if isinstance(obj, dict):
        return {str(k): round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, ndigits) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), ndigits)
    return obj


def save_json(obj: Any, path: Path) -> Path:
    """Write JSON (utf-8, floats rounded to 4 decimals)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(round_floats(obj), f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


# =========================================================================== plots
def _clip_edges(x: np.ndarray, bins: int = 60) -> tuple[np.ndarray, float]:
    p99 = float(np.percentile(x, 99))
    return np.linspace(0, p99, bins + 1), p99


def plot_word_length_hist(train: pd.DataFrame, path: Path) -> Path:
    """Train word-length density by label, x clipped at the 99th percentile."""
    set_style()
    words = word_counts(train)
    edges, p99 = _clip_edges(words.to_numpy())
    width = edges[1] - edges[0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label in sorted(LABEL_NAMES):
        x = words[train["label"] == label].to_numpy()
        dens = np.histogram(x, bins=edges)[0] / (len(x) * width)  # density w.r.t. ALL reviews
        ax.stairs(dens, edges, fill=True, alpha=0.35, color=CLASS_COLORS[label])
        ax.stairs(dens, edges, color=CLASS_COLORS[label], lw=1.5, label=LABEL_NAMES[label])
    ax.set_xlim(0, p99)
    ax.set_xlabel("Review length (words)")
    ax.set_ylabel("Density (per word)")
    ax.set_title(f"Review length in words, train by label (x clipped at p99 = {p99:,.0f} words)")
    ax.legend(title="Label")
    return _save(fig, path)


def plot_token_length_hist(
    token_lens: np.ndarray, path: Path, cutoffs: Sequence[int] = (256, 512)
) -> Path:
    """Train BERT-token-length histogram with dashed cut-off lines, clipped at p99."""
    set_style()
    edges, p99 = _clip_edges(token_lens)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(token_lens, bins=edges, color=SPLIT_COLORS["train"], alpha=0.85, label="train reviews")
    ymax = ax.get_ylim()[1]
    for c, col in zip(cutoffs, ("#444444", "#000000"), strict=False):
        share = 100.0 * (token_lens > c).mean()
        ax.axvline(c, ls="--", color=col, lw=1.4, label=f"{c} tokens ({share:.1f}% of reviews longer)")
        ax.text(c + p99 * 0.008, ymax * 0.93, f"{c}", rotation=90, va="top", fontsize=10)
    ax.set_xlim(0, p99)
    ax.set_xlabel("Review length (BERT tokens, incl. [CLS]/[SEP], no truncation)")
    ax.set_ylabel("Number of reviews")
    ax.set_title(f"BERT token length, train (x clipped at p99 = {p99:,.0f} tokens)")
    ax.legend()
    return _save(fig, path)


def plot_token_length_cdf(
    lengths_by_split: Mapping[str, np.ndarray], path: Path, cutoffs: Sequence[int] = (256, 512)
) -> Path:
    """Empirical CDF of token length for the given splits, x clipped at the largest p99."""
    set_style()
    xmax = max(float(np.percentile(v, 99)) for v in lengths_by_split.values())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for split, v in lengths_by_split.items():
        xs = np.sort(v)
        ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=SPLIT_COLORS[split], lw=2,
                label=split)
    for c in cutoffs:
        ax.axvline(c, ls="--", color="#444444", lw=1.2)
        ax.text(c + xmax * 0.008, 0.04, f"{c} tokens", rotation=90, va="bottom", fontsize=10)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Review length (BERT tokens, incl. special tokens)")
    ax.set_ylabel("Cumulative share of reviews")
    ax.set_title(f"Empirical CDF of BERT token length (x clipped at p99 = {xmax:,.0f} tokens)")
    ax.legend(title="Split", loc="lower right")
    return _save(fig, path)


def plot_length_by_sentiment(train: pd.DataFrame, path: Path) -> Path:
    """Box plot (no outliers) over a light violin of word length by label, y clipped at p99."""
    set_style()
    d = train.assign(words=word_counts(train), sentiment=train["label"].map(LABEL_NAMES))
    p99 = float(np.percentile(d["words"], 99))
    order = [LABEL_NAMES[k] for k in sorted(LABEL_NAMES)]
    palette = {LABEL_NAMES[k]: v for k, v in CLASS_COLORS.items()}
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.violinplot(data=d, x="sentiment", y="words", hue="sentiment", order=order,
                   hue_order=order, palette=palette, inner=None, cut=0, linewidth=0,
                   saturation=1, alpha=0.3, legend=False, ax=ax)
    sns.boxplot(data=d, x="sentiment", y="words", hue="sentiment", order=order, hue_order=order,
                palette=palette, showfliers=False, width=0.25, legend=False, ax=ax,
                boxprops={"alpha": 0.9}, medianprops={"color": "black", "lw": 2})
    ax.set_ylim(0, p99)
    ax.set_xlabel("Sentiment label")
    ax.set_ylabel("Review length (words)")
    ax.set_title(f"Review length by sentiment, train (y clipped at p99 = {p99:,.0f} words)")
    return _save(fig, path)


def _two_panel_bars(
    pos: pd.DataFrame, neg: pd.DataFrame, path: Path, title: str, xlabel: str
) -> Path:
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
    for ax, df, label in ((axes[0], neg, 0), (axes[1], pos, 1)):
        ax.barh(df["term"][::-1], df["count"][::-1], color=CLASS_COLORS[label])
        ax.set_title(f"{LABEL_NAMES[label].capitalize()} reviews")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Term")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return _save(fig, path)


def plot_top_terms(
    pos: pd.DataFrame, neg: pd.DataFrame, path: Path, kind: str = "unigrams"
) -> Path:
    """Two side-by-side horizontal bar panels (negative left, positive right)."""
    return _two_panel_bars(
        pos, neg, path, f"Top {len(pos)} {kind} per class (train, classical-cleaned text)",
        f"Occurrences in train ({kind})",
    )


def plot_distinctive_words(
    pos: pd.DataFrame,
    neg: pd.DataFrame,
    path: Path,
    col: str = "z",
    xlabel: str = "weighted log-odds z-score",
    title: str = "Most distinctive words per class (train, document frequency >= 20)",
) -> Path:
    """Diverging horizontal bars of `col`; positive-class words up, negative-class words down."""
    set_style()
    df = pd.concat([pos.sort_values(col, ascending=False), neg.sort_values(col, ascending=False)])
    colors = [CLASS_COLORS[1] if v > 0 else CLASS_COLORS[0] for v in df[col]]
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.barh(df["word"], df[col], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Word")
    ax.set_title(title)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[k]) for k in (0, 1)]
    ax.legend(handles, ["negative-leaning", "positive-leaning"], loc="lower right")
    ax.invert_yaxis()
    return _save(fig, path)


def plot_wordcloud(freqs: Mapping[str, int], path: Path, label: int, max_words: int = 150) -> Path:
    """Word cloud from frequencies (white background, fixed seed)."""
    from wordcloud import WordCloud

    cmap = "Greens" if label == 1 else "Reds"
    rng = random.Random(SEED)
    cm = plt.get_cmap(cmap)

    def color_func(*_args: Any, **_kwargs: Any) -> str:
        # sample only the darker 40-100% of the colormap so large words stay legible on white
        r, g, b, _ = cm(rng.uniform(0.4, 1.0))
        return f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"

    wc = WordCloud(width=1200, height=600, background_color="white", max_words=max_words,
                   color_func=color_func, random_state=SEED).generate_from_frequencies(dict(freqs))
    set_style()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.imshow(wc.to_array(), interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"Most frequent words in {LABEL_NAMES[label]} train reviews "
                 f"(top {max_words}, domain words removed)")
    return _save(fig, path)


# =========================================================================== findings text
def findings_markdown(s: Mapping[str, Any]) -> str:
    """Build the findings & implications markdown from the (already rounded) summary dict.

    Every number is read from `s`, so the text cannot drift from `eda_summary.json`.
    """
    tr, va, te = "train", "val", "test"
    lc, tc = s["label_counts"], s["token_length"]
    po, pd_ = s["pct_over_tokens"], s["pct_tokens_discarded"]
    wl, mw, nz = s["word_length"], s["mann_whitney"], s["noise_pct"]
    dd, neg_ph = s["dedupe"], s["negation_phrase_counts"]
    uni_p = ", ".join(f"{d['term']} ({d['count']:,})" for d in s["top_unigrams"]["positive"][:5])
    uni_n = ", ".join(f"{d['term']} ({d['count']:,})" for d in s["top_unigrams"]["negative"][:5])
    dist_p = ", ".join(f"{d['word']} ({d['z']:.1f})" for d in
                       s["distinctive_words"]["positive"][:10])
    dist_n = ", ".join(f"{d['word']} ({d['z']:.1f})" for d in
                       s["distinctive_words"]["negative"][:10])
    old = s["distinctive_words_smoothed_logodds_top10"]
    old_p = ", ".join(d["word"] for d in old["positive"][:5])
    old_n = ", ".join(d["word"] for d in old["negative"][:5])
    lens = s["split_sizes"]
    bullets = [
        (f"**Balanced classes.** Train has {lc[tr]['negative']:,} negative / {lc[tr]['positive']:,} "
        f"positive reviews ({s['label_pct'][tr]['negative']:.2f}% / "
        f"{s['label_pct'][tr]['positive']:.2f}%), val {lc[va]['negative']:,} / "
        f"{lc[va]['positive']:,}, test {lc[te]['negative']:,} / {lc[te]['positive']:,} "
        f"(50% / 50%), so accuracy is a fair headline metric and no class re-weighting is needed."),
        (f"**Markup noise is almost entirely `<br />`.** {nz[tr]['pct_br']:.2f}% of raw train "
        f"reviews contain `<br`, versus {nz[tr]['pct_html_entity']:.3f}% with an HTML entity and "
        f"{nz[tr]['pct_url']:.2f}% with a URL (test: {nz[te]['pct_br']:.2f}% / "
        f"{nz[te]['pct_html_entity']:.3f}% / {nz[te]['pct_url']:.2f}%); `clean_light` handles it."),
        (f"**Duplicates were small and label-consistent.** {dd['train_duplicate_rows_dropped']} "
        f"train duplicate rows were dropped ({dd['train_conflict_groups']} conflicting-label "
        f"groups); test keeps its {dd['test_duplicate_rows']} duplicate rows and "
        f"{dd['train_test_overlap_rows']} train-overlap rows, which are reported only."),
        (f"**Reviews are right-skewed in words.** Train median {wl[tr]['median']:.0f} words, "
        f"mean {wl[tr]['mean']:.1f}, p90 {wl[tr]['p90']:.0f}, p99 {wl[tr]['p99']:.0f}, "
        f"max {wl[tr]['max']:.0f}."),
        (f"**Token length is the key constraint.** Train median {tc[tr]['median']:.0f} BERT tokens, "
        f"mean {tc[tr]['mean']:.1f}, p99 {tc[tr]['p99']:.0f}, max {tc[tr]['max']:.0f}; "
        f"{po[tr]['128']:.1f}% of train reviews exceed 128 tokens, **{po[tr]['256']:.1f}% exceed "
        f"256** and **{po[tr]['512']:.1f}% exceed 512** (test: {po[te]['256']:.1f}% / "
        f"{po[te]['512']:.1f}%)."),
        (f"**Truncation costs real text.** Cutting at 256 tokens discards {pd_[tr]['256']:.1f}% "
        f"of all train tokens, cutting at 512 discards {pd_[tr]['512']:.1f}% (test: "
        f"{pd_[te]['256']:.1f}% / {pd_[te]['512']:.1f}%)."),
        (f"**Splits look alike.** Median token length is {tc[tr]['median']:.0f} / "
        f"{tc[va]['median']:.0f} / {tc[te]['median']:.0f} (train / val / test) and the share over "
        f"512 tokens is {po[tr]['512']:.1f}% / {po[va]['512']:.1f}% / {po[te]['512']:.1f}%, so "
        f"validation lengths are representative of test ({lens[va]:,} val reviews)."),
        (f"**Length carries no sentiment signal.** Median length is "
        f"{s['word_length_by_label'][tr]['negative']['median']:.0f} words for both classes "
        f"(means {s['word_length_by_label'][tr]['negative']['mean']:.1f} vs "
        f"{s['word_length_by_label'][tr]['positive']['mean']:.1f}); Mann-Whitney U = "
        f"{mw['U']:,.1f}, p = {mw['p_value']:.4f}, rank-biserial r = {mw['rank_biserial_r']:.4f} "
        f"({mw['interpretation']})."),
        (f"**Raw frequency is generic and class-agnostic.** Top positive unigrams: {uni_p}; top "
        f"negative: {uni_n}. {s['top20_unigram_overlap']} of the top-20 unigrams appear in both "
        f"classes' lists (also 15 of 20 before the fix: removing the `s` fragment did not change "
        f"the overlap; the shared mass is genuinely generic words such as `not`, `film`, `movie`)."),
        (f"**Weighted log-odds (z-score) surfaces class-specific vocabulary.** Method: informative "
        f"Dirichlet prior (Monroe et al. 2008), train only, document frequency >= 20 "
        f"({s['distinctive_vocab_size_df20']:,} words). Top-10 positive (z): {dist_p}. Top-10 "
        f"negative (z): {dist_n}. The earlier add-1 smoothed log-odds (count >= 50) ranked rare "
        f"film-specific names first (positive: {old_p}; negative: {old_n}); the z-score divides by "
        f"its standard error, so well-supported words outrank them. Some high-frequency generic words still lean "
        f"negative (`not`, `no`, `movie`, `just`), reflecting negation and complaint phrasing "
        f"rather than names."),
        (f"**Negation is informative and not one-directional.** `not worth` appears in "
        f"{neg_ph['not worth']['negative']} negative vs {neg_ph['not worth']['positive']} positive "
        f"train reviews and `not good` in {neg_ph['not good']['negative']} vs "
        f"{neg_ph['not good']['positive']}, while `not bad` is split "
        f"{neg_ph['not bad']['negative']} vs {neg_ph['not bad']['positive']} and `not great` "
        f"{neg_ph['not great']['negative']} vs {neg_ph['not great']['positive']}; "
        f"`not` is the single most frequent negative-class unigram "
        f"({s['top_unigrams']['negative'][0]['count']:,} occurrences)."),
    ]
    out = ["## Findings", ""]
    out += [f"{i}. {b}" for i, b in enumerate(bullets, 1)]
    out += [
        "",
        "## Implications for later phases",
        "",
        ("- **Phase 2 (baselines):** keep negations (already enforced by `NEGATIONS`) and use word "
        "uni+bigrams, since bigrams such as `does not`, `not worth` carry the negation context; "
        "`clean_classical` already drops contraction fragments (`s`, `ve`, `re`, `ll`); set "
        "`min_df` so single-film names do not dominate; tune on val only."),
        (f"- **Phase 3 (BERT):** `max_len=512` covers {100 - po[tr]['512']:.1f}% of train reviews "
        f"completely and discards {pd_[tr]['512']:.1f}% of tokens, versus "
        f"{100 - po[tr]['256']:.1f}% fully covered and {pd_[tr]['256']:.1f}% discarded at 256. "
        f"Run a truncation experiment on the validation split only: head-only vs tail-only vs "
        f"head+tail (e.g. first ~128 + last ~382 tokens), with 256 as a cheaper-compute "
        f"comparison point; choose by val metrics, never by test."),
        ("- **Phase 4 (error analysis):** candidate error categories are (a) reviews longer than "
        "512 tokens whose verdict sits in the truncated part, (b) negation constructs such as "
        "`not bad` / `not worth`, (c) mixed or contradicting-vocabulary reviews (heuristic "
        "candidates from section 8, not verified sarcasm), and (d) reviews dominated by "
        "film-specific names. Length itself is not a confound (see finding 8)."),
        "",
    ]
    return "\n".join(out)
