# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: bert-imdb
#     language: python
#     name: bert-imdb
# ---

# %% [markdown]
# # Phase 1B — Exploratory data analysis: IMDb sentiment
#
# All logic lives in `src/eda.py`; this notebook only calls it. Distribution-level analysis uses
# train, val and test; content-level analysis (n-grams, word clouds, sample reviews) uses **train
# only** — no test review text is ever displayed. "Answer" cells are rendered from the computed
# numbers, so the text cannot drift from the results.

# %% [markdown]
# ## 0. Setup
#
# **Question:** what do the processed splits look like (shape, dtypes, nulls) before any analysis?

# %%
import json
import random
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display
from transformers import set_seed

from src import eda
from src.config import (
    EDA_DIR,
    EDA_FIGURES_DIR,
    LABEL_NAMES,
    MANIFEST_PATH,
    SEED,
    ensure_dirs,
)
from src.data import clean_classical, clean_light, load_splits

random.seed(SEED)
np.random.seed(SEED)
set_seed(SEED)
ensure_dirs()
eda.set_style()
pd.set_option("display.max_colwidth", 220)
pd.set_option("display.width", 200)


def md(text: str) -> None:
    """Render a markdown string."""
    display(Markdown(text))


def show(path: Path) -> None:
    """Display a saved figure."""
    display(Image(filename=str(path)))


splits = load_splits()
with open(MANIFEST_PATH, encoding="utf-8") as f:
    manifest = json.load(f)
train, val, test = splits["train"], splits["val"], splits["test"]
summary: dict = {}

# %%
for name, df in splits.items():
    print(f"{name}: shape={df.shape}, nulls={int(df.isna().sum().sum())}")
print()
print(train.dtypes.to_string())

# %%
head = train.head().copy()
head["text"] = head["text"].str.slice(0, 200)
head["text_clean"] = head["text_clean"].str.slice(0, 200)
display(head)

# %%
md(
    f"**Answer.** Three splits with exactly the columns `review_id, text, text_clean, label`: "
    f"train {len(train):,}, val {len(val):,}, test {len(test):,} rows, "
    f"{sum(int(d.isna().sum().sum()) for d in splits.values())} null values in total."
)

# %% [markdown]
# ## 1. Class balance
#
# **Question:** are the classes balanced in every split (so accuracy is a fair headline metric)?

# %%
balance = eda.class_balance_table(splits)
summary["split_sizes"] = {k: len(v) for k, v in splits.items()}
summary["label_counts"] = {
    s: {r["name"]: int(r["count"]) for _, r in balance[balance["split"] == s].iterrows()}
    for s in splits
}
summary["label_pct"] = {
    s: {r["name"]: float(r["pct"]) for _, r in balance[balance["split"] == s].iterrows()}
    for s in splits
}
display(balance.pivot(index="split", columns="name", values=["count", "pct"]).loc[list(splits)])
show(eda.plot_class_balance(balance, EDA_FIGURES_DIR / "01_class_balance.png"))

# %%
lc, lp = summary["label_counts"], summary["label_pct"]
md(
    f"**Answer.** Yes. Train is {lp['train']['negative']:.2f}% negative / "
    f"{lp['train']['positive']:.2f}% positive ({lc['train']['negative']:,} / "
    f"{lc['train']['positive']:,}) after deduplication, val is {lp['val']['negative']:.2f}% / "
    f"{lp['val']['positive']:.2f}% (stratified), and test is exactly "
    f"{lp['test']['negative']:.0f}% / {lp['test']['positive']:.0f}%. The imbalance never exceeds "
    f"{max(abs(lp[s]['positive'] - 50) for s in lp):.2f} percentage points."
)

# %% [markdown]
# ## 2. Noise & duplicates
#
# **Question:** how much HTML / URL noise is in the raw text, and what did the data pipeline do
# about duplicates?

# %%
noise = {s: eda.noise_stats(df) for s, df in splits.items()}
summary["noise_pct"] = noise
noise_df = pd.DataFrame(noise).T.rename(
    columns={"pct_br": "% with <br", "pct_html_entity": "% with &entity;", "pct_url": "% with URL"}
)
display(noise_df)

# %%
ex = train[train["text"].str.contains("<br", regex=False)].iloc[0]
print("BEFORE (raw, first 400 chars):\n", ex["text"][:400], "\n")
print("AFTER  (clean_light, first 400 chars):\n", clean_light(ex["text"])[:400])
assert clean_light(ex["text"]) == ex["text_clean"]

# %%
dd = manifest["dedupe"]
summary["dedupe"] = dd
why = {
    "train_duplicate_rows_dropped": (
        "Exact duplicates (after light cleaning + lowercasing) would leak between train and val "
        "and double-weight some reviews, so only the first copy is kept."
    ),
    "train_conflict_groups": (
        "Duplicates with different labels would be unlearnable noise, so such groups would be "
        "dropped entirely (none occurred)."
    ),
    "test_duplicate_rows": (
        "Test is never altered: it must remain the official benchmark, so duplicates are only "
        "counted."
    ),
    "train_test_overlap_rows": (
        "Reviews appearing in both train and test are reported only (not removed from test), "
        "so the size of this possible leak is documented."
    ),
}
decisions = pd.DataFrame(
    [(k, dd[k], text) for k, text in why.items()], columns=["stat", "value", "decision"]
)
display(decisions)

# %%
md(
    f"**Answer.** The only widespread noise is the HTML line break: {noise['train']['pct_br']:.2f}% "
    f"of raw train reviews contain `<br` (val {noise['val']['pct_br']:.2f}%, test "
    f"{noise['test']['pct_br']:.2f}%), against {noise['train']['pct_html_entity']:.3f}% with an "
    f"HTML entity and {noise['train']['pct_url']:.2f}% with a URL in train. Deduplication removed "
    f"{dd['train_duplicate_rows_dropped']} train rows ({dd['train_conflict_groups']} "
    f"conflicting-label groups); test keeps its {dd['test_duplicate_rows']} duplicate rows and "
    f"{dd['train_test_overlap_rows']} rows that also occur in train."
)

# %% [markdown]
# ## 3. Review length in words
#
# **Question:** how long are reviews in words, and how do the splits and labels compare?

# %%
for df in splits.values():
    df["n_words"] = eda.word_counts(df)
wl = {s: eda.describe_lengths(df["n_words"]) for s, df in splits.items()}
wl_label = {
    s: {
        LABEL_NAMES[k]: eda.describe_lengths(g["n_words"])
        for k, g in df.groupby("label")
    }
    for s, df in splits.items()
}
summary["word_length"] = wl
summary["word_length_by_label"] = wl_label
display(eda.describe_table({s: df["n_words"] for s, df in splits.items()}).round(1))
display(
    eda.describe_table(
        {f"{s}/{LABEL_NAMES[k]}": g["n_words"] for s, df in splits.items()
         for k, g in df.groupby("label")}
    ).round(1)
)
show(eda.plot_word_length_hist(train, EDA_FIGURES_DIR / "02_word_length_hist.png"))

# %%
md(
    f"**Answer.** Reviews are strongly right-skewed: in train the median is {wl['train']['median']:.0f} "
    f"words but the mean {wl['train']['mean']:.1f}, p90 {wl['train']['p90']:.0f}, p99 "
    f"{wl['train']['p99']:.0f} and max {wl['train']['max']:.0f}. Val (median "
    f"{wl['val']['median']:.0f}) and test (median {wl['test']['median']:.0f}) have the same shape, "
    f"and the two label curves in the histogram overlap almost completely."
)

# %% [markdown]
# ## 4. Review length in BERT tokens
#
# **Question:** how many reviews and how much text would not fit in BERT's 512-token window (or a
# cheaper 256 / 128 window)? Counts use the `bert-base-uncased` fast tokenizer on `text_clean`,
# `add_special_tokens=True`, no truncation, single process.

# %%
tok = {s: eda.token_lengths(df["text_clean"]) for s, df in splits.items()}
for s, df in splits.items():
    df["n_tokens"] = tok[s]
tl = {s: eda.describe_lengths(pd.Series(v)) for s, v in tok.items()}
over = {s: eda.pct_over(v, [128, 256, 512]) for s, v in tok.items()}
disc = {s: {m: eda.pct_tokens_discarded(v, m) for m in (256, 512)} for s, v in tok.items()}
summary["token_length"] = tl
summary["pct_over_tokens"] = {s: {str(k): v for k, v in d.items()} for s, d in over.items()}
summary["pct_tokens_discarded"] = {s: {str(k): v for k, v in d.items()} for s, d in disc.items()}

display(eda.describe_table({s: pd.Series(v) for s, v in tok.items()}).round(1))
display(pd.DataFrame(over).T.rename(columns=lambda c: f"% reviews > {c} tokens").round(2))
display(pd.DataFrame(disc).T.rename(columns=lambda c: f"% tokens discarded at {c}").round(2))

# %%
show(eda.plot_token_length_hist(tok["train"], EDA_FIGURES_DIR / "03_token_length_hist.png"))
show(
    eda.plot_token_length_cdf(
        {"train": tok["train"], "test": tok["test"]}, EDA_FIGURES_DIR / "04_token_length_cdf.png"
    )
)

# %%
o, d, t = summary["pct_over_tokens"], summary["pct_tokens_discarded"], tl
md(
    f"**Answer.** The median train review is {t['train']['median']:.0f} tokens (mean "
    f"{t['train']['mean']:.1f}, p99 {t['train']['p99']:.0f}, max {t['train']['max']:.0f}). "
    f"**{o['train']['512']:.1f}% of train reviews exceed 512 tokens** and "
    f"**{o['train']['256']:.1f}% exceed 256** ({o['train']['128']:.1f}% exceed 128); in test "
    f"the figures are {o['test']['512']:.1f}% / {o['test']['256']:.1f}% / {o['test']['128']:.1f}%. "
    f"Truncating at 256 would discard {d['train']['256']:.1f}% of all train tokens, truncating at "
    f"512 would discard {d['train']['512']:.1f}% (test: {d['test']['256']:.1f}% / "
    f"{d['test']['512']:.1f}%).\n\n"
    f"**Implication for Phase 3.** `max_len=512` is the natural choice: it fully covers "
    f"{100 - o['train']['512']:.1f}% of reviews and loses the least text, while 256 fully covers only "
    f"{100 - o['train']['256']:.1f}% and drops about a third of the tokens. Because the long tail "
    f"is not negligible, Phase 3 should run a truncation experiment on the **validation** split — "
    f"head-only vs tail-only vs head+tail (the verdict may sit at the end of a long review) — and may "
    f"use 256 as a cheaper-compute comparison. Test is never used to choose."
)

# %% [markdown]
# ## 5. Length vs sentiment
#
# **Question:** does review length differ between positive and negative reviews, and is any
# difference practically meaningful? (Train; Mann–Whitney U, two-sided; effect size = rank-biserial
# correlation with positive as group A, so r > 0 means positive reviews tend to be longer.)

# %%
pos_w = train.loc[train["label"] == 1, "n_words"]
neg_w = train.loc[train["label"] == 0, "n_words"]
mw = eda.mann_whitney(pos_w, neg_w)
mw["group_a"], mw["group_b"] = "positive", "negative"
mw["interpretation"] = eda.rank_biserial_label(mw["rank_biserial_r"])
summary["mann_whitney"] = mw
display(
    train.groupby(train["label"].map(LABEL_NAMES))["n_words"].agg(["median", "mean", "count"]).round(2)
)
display(pd.Series(mw, name="Mann-Whitney (word length)").to_frame())
show(eda.plot_length_by_sentiment(train, EDA_FIGURES_DIR / "05_length_by_sentiment.png"))

# %%
sig = "statistically significant" if mw["p_value"] < 0.05 else "not statistically significant"
md(
    f"**Answer.** Median length is {neg_w.median():.0f} words (negative) vs {pos_w.median():.0f} "
    f"(positive); means are {neg_w.mean():.1f} vs {pos_w.mean():.1f}. Mann–Whitney U = "
    f"{mw['U']:,.1f}, p = {mw['p_value']:.4f} ({sig} at 0.05), rank-biserial r = "
    f"{mw['rank_biserial_r']:.4f} ({mw['interpretation']}). The difference is "
    f"{'practically negligible' if abs(mw['rank_biserial_r']) < 0.1 else 'practically non-trivial'}"
    f": length alone cannot separate the classes, so it is not a useful feature and, importantly, "
    f"truncation will not systematically hurt one class more than the other."
)

# %% [markdown]
# ## 6. Frequent words and bigrams per class (train, `clean_classical` text)
#
# **Question:** which words and bigrams are most frequent per class, and which are genuinely
# *distinctive* (weighted log-odds z-score with an informative Dirichlet prior, Monroe et al. 2008,
# words appearing in ≥ 20 train reviews)? `clean_classical` now drops single letters and `ve/re/ll`
# fragments, so `film's` becomes `film` (no stray `s` token).

# %%
assert (train["review_id"].str.startswith("train_")).all()  # content analysis: train only
train["classical"] = train["text"].map(clean_classical)
cl_pos, cl_neg = train.loc[train["label"] == 1, "classical"], train.loc[train["label"] == 0, "classical"]
uni_pos, uni_neg = eda.unigram_counts(cl_pos), eda.unigram_counts(cl_neg)
bi_pos, bi_neg = eda.bigram_counts(cl_pos), eda.bigram_counts(cl_neg)
top_uni = {"positive": eda.top_n(uni_pos, 20), "negative": eda.top_n(uni_neg, 20)}
top_bi = {"positive": eda.top_n(bi_pos, 20), "negative": eda.top_n(bi_neg, 20)}
summary["top_unigrams"] = {k: v.to_dict("records") for k, v in top_uni.items()}
summary["top_bigrams"] = {k: v.to_dict("records") for k, v in top_bi.items()}
summary["top20_unigram_overlap"] = len(set(top_uni["positive"]["term"]) & set(top_uni["negative"]["term"]))
display(pd.concat({k: v.set_index("term")["count"] for k, v in top_uni.items()}, axis=1).fillna(0).astype(int))

# %%
show(eda.plot_top_terms(top_uni["positive"], top_uni["negative"],
                        EDA_FIGURES_DIR / "06_top_unigrams.png", "unigrams"))
show(eda.plot_top_terms(top_bi["positive"], top_bi["negative"],
                        EDA_FIGURES_DIR / "07_top_bigrams.png", "bigrams"))

# %%
# Primary method: weighted log-odds with informative Dirichlet prior (z-score), document freq >= 20.
wlo = eda.weighted_log_odds_table(cl_pos, cl_neg, min_df=20)
dist = eda.top_distinctive(wlo, 20, col="z")
summary["distinctive_words"] = {
    k: v[["word", "z", "delta"]].to_dict("records") for k, v in dist.items()
}
summary["distinctive_words_method"] = (
    "weighted log-odds, informative Dirichlet prior (Monroe, Colaresi & Quinn 2008); "
    "train only; document frequency >= 20"
)
summary["distinctive_vocab_size_df20"] = len(wlo)
display(pd.concat({k: v[["word", "z", "delta"]] for k, v in dist.items()}, axis=1).round(3))
show(eda.plot_distinctive_words(dist["positive"], dist["negative"],
                                EDA_FIGURES_DIR / "08_distinctive_words.png"))

# %% [markdown]
# **Comparison: the old method.** Add-1 smoothed log-odds with a minimum total count of 50.

# %%
lo = eda.log_odds_table(uni_pos, uni_neg, min_total=50)
dist_old = eda.top_distinctive(lo, 10)
summary["distinctive_words_smoothed_logodds_top10"] = {
    k: v[["word", "log_odds"]].to_dict("records") for k, v in dist_old.items()
}
display(pd.concat({k: v[["word", "log_odds"]] for k, v in dist_old.items()}, axis=1).round(3))
md(
    "Smoothed log-odds ranks rare, class-exclusive words (film-specific names) highest because it "
    "ignores how much evidence a count provides; the z-score divides by its standard error, so "
    "frequent words with a consistent class skew outrank rare names, which is why it is used instead."
)

# %%
shared = set(top_uni["positive"]["term"]) & set(top_uni["negative"]["term"])
generic = [w for w in ("movie", "film", "not", "like") if w in shared]
md(
    f"**Answer.** Raw frequency is dominated by generic words shared by both classes: "
    f"{len(shared)} of the top-20 unigrams appear in both lists, including "
    f"{', '.join(f'`{w}`' for w in generic)} (positive vs negative counts: `film` "
    f"{uni_pos['film']:,} vs {uni_neg['film']:,}; `movie` {uni_pos['movie']:,} vs "
    f"{uni_neg['movie']:,}). The stray `s` token is gone after the `clean_classical` fix. Bigrams "
    f"such as `{top_bi['positive'].loc[0, 'term']}` and `{top_bi['negative'].loc[0, 'term']}` show "
    f"how often negation occurs in both classes. The weighted log-odds z-score removes the shared "
    f"mass: {len(wlo):,} words pass the document-frequency ≥ 20 filter; the most positive-leaning "
    f"are {', '.join(dist['positive']['word'][:5])} and the most negative-leaning "
    f"{', '.join(dist['negative']['word'][:5])}."
)

# %% [markdown]
# ## 7. Word clouds (train)
#
# **Question:** what does the vocabulary of each class look like once the domain words
# `movie, movies, film, films, one, br` are removed? (Clouds use `clean_classical` unigram
# frequencies, max 150 words, `random_state=42`. No other words are removed, so `not` and the
# `not` may appear.)

# %%
wc_pos = eda.unigram_counts(cl_pos, exclude=eda.DOMAIN_WORDS)
wc_neg = eda.unigram_counts(cl_neg, exclude=eda.DOMAIN_WORDS)
show(eda.plot_wordcloud(wc_pos, EDA_FIGURES_DIR / "09_wordcloud_positive.png", label=1))
show(eda.plot_wordcloud(wc_neg, EDA_FIGURES_DIR / "10_wordcloud_negative.png", label=0))

# %%
md(
    f"**Answer.** After removing the domain words, the clouds are still dominated by high-frequency "
    f"generic terms (top positive: {', '.join(t for t, _ in wc_pos.most_common(5))}; top negative: "
    f"{', '.join(t for t, _ in wc_neg.most_common(5))}), so frequency clouds are only weakly "
    f"discriminative — consistent with the weighted log-odds analysis, which is the more informative view."
)

# %% [markdown]
# ## 8. Sample and tricky reviews (train only)
#
# **Question:** what do typical reviews look like, which reviews use vocabulary that contradicts
# their label, and how common are short negation phrases?

# %%
samples = eda.sample_reviews(train, 3, seed=SEED)
for _, r in samples.iterrows():
    print(f"[{r['review_id']}] {LABEL_NAMES[r['label']].upper()}")
    print(r["text_clean"][:600] + ("..." if len(r["text_clean"]) > 600 else ""))
    print()

# %%
dist50 = eda.top_distinctive(wlo, 50, col="z")
cand = eda.contradiction_candidates(
    train, train["classical"], dist50["positive"]["word"], dist50["negative"]["word"],
    top_k=3, max_chars=1500,
)
summary["contradiction_candidates"] = cand[
    ["review_id", "label", "score", "n_own", "n_opposite"]
].to_dict("records")
print("HEURISTIC candidates (opposite-class vocabulary minus own-class vocabulary).")
print("Not verified sarcasm / mixed sentiment; to be revisited in Phase 4 error analysis.\n")
for _, r in cand.iterrows():
    print(f"[{r['review_id']}] label={LABEL_NAMES[r['label']]} score={r['score']} "
          f"(opposite={r['n_opposite']}, own={r['n_own']})")
    print(r["text_clean"][:600] + ("..." if len(r["text_clean"]) > 600 else ""))
    print()

# %%
neg_counts = eda.negation_phrase_counts(train)
summary["negation_phrase_counts"] = {
    r["phrase"]: {"negative": int(r["negative"]), "positive": int(r["positive"])}
    for _, r in neg_counts.iterrows()
}
display(neg_counts)

# %%
nc = summary["negation_phrase_counts"]
md(
    f"**Answer.** Typical reviews are long, informal and mix plot summary with opinion. The "
    f"contradicting-vocabulary heuristic surfaces {len(cand)} candidates (scores "
    f"{cand['score'].min()}–{cand['score'].max()}); these are only *candidates* for sarcasm or mixed "
    f"sentiment and will be revisited in Phase 4. Short negation phrases are clearly "
    f"label-relevant but not one-directional: `not worth` occurs in {nc['not worth']['negative']} "
    f"negative vs {nc['not worth']['positive']} positive reviews, `not good` "
    f"{nc['not good']['negative']} vs {nc['not good']['positive']}, while `not bad` "
    f"({nc['not bad']['negative']} vs {nc['not bad']['positive']}) and `not great` "
    f"({nc['not great']['negative']} vs {nc['not great']['positive']}) are close to evenly split. "
    f"Removing negations would destroy exactly this signal, which motivates keeping them in "
    f"`clean_classical` and not touching BERT's raw text."
)

# %% [markdown]
# ## 9. Findings & implications

# %%
summary_rounded = eda.round_floats(summary)
findings = eda.findings_markdown(summary_rounded)
eda.save_json(summary, EDA_DIR / "eda_summary.json")
with open(EDA_DIR / "eda_findings.md", "w", encoding="utf-8") as f:
    f.write(findings)
md(findings)
