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
# # Phase 2B — Classical baselines: analysis & findings
#
# All logic lives in `src/` (`src/baselines.py`, `src/evaluate.py`); this notebook only calls it.
# **No model is trained or tuned here** — it reads the artefacts written by
# `python -m src.baselines` (Phase 2A). Only the **train** and **val** splits are loaded; the test
# split is never read in Phase 2. Every number in the "Answer" cells and in the final findings is
# computed from the artefacts, then saved to `results/baselines/baselines_summary.json`.

# %% [markdown]
# ## 0. Setup
#
# **Question:** are all Phase 2A artefacts present, and what do the headline results look like?

# %%
import json
import random
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display
from transformers import set_seed

from src import baselines as bl
from src import evaluate as ev
from src.config import (
    BASELINES_FIGURES_DIR,
    BASELINES_MODELS_DIR,
    BASELINES_RESULTS_DIR,
    EDA_DIR,
    EXPERIMENTS_LOG,
    MODEL_DISPLAY_NAMES,
    SEED,
    ensure_dirs,
)
from src.data import NEGATIONS, load_splits
from src.eda import save_json, set_style, token_lengths

random.seed(SEED)
np.random.seed(SEED)
set_seed(SEED)
ensure_dirs()
set_style()
pd.set_option("display.max_colwidth", 700)
pd.set_option("display.width", 200)

KEYS = list(bl.MODEL_KEYS)  # ["nb", "lr", "svm"]
NAMES = {k: MODEL_DISPLAY_NAMES[k] for k in KEYS}


def md(text: str) -> None:
    """Render a markdown string."""
    display(Markdown(text))


def show(path: Path) -> None:
    """Display a saved figure."""
    display(Image(filename=str(path)))


# Artefact check: stop (do NOT train) if anything from 2A is missing.
required = (
    [BASELINES_MODELS_DIR / f"{k}.joblib" for k in KEYS]
    + [BASELINES_RESULTS_DIR / f"cv_results_{k}.csv" for k in KEYS]
    + [BASELINES_RESULTS_DIR / f"{k}_results.json" for k in KEYS]
    + [BASELINES_RESULTS_DIR / f"top_features_{k}.csv" for k in ("lr", "svm")]
    + [
        BASELINES_RESULTS_DIR / "val_predictions.parquet",
        BASELINES_RESULTS_DIR / "baseline_results.csv",
        EXPERIMENTS_LOG,
        EDA_DIR / "eda_summary.json",
    ]
)
missing = [str(p) for p in required if not p.exists()]
if missing:
    raise FileNotFoundError(
        "Phase 2A artefacts missing — run `python -m src.baselines` from the shell first:\n"
        + "\n".join(missing)
    )

splits = load_splits(("train", "val"))  # test is never loaded in Phase 2
train, val = splits["train"], splits["val"]
results = {
    k: json.loads((BASELINES_RESULTS_DIR / f"{k}_results.json").read_text(encoding="utf-8"))
    for k in KEYS
}
cv = {k: bl.load_cv_frame(BASELINES_RESULTS_DIR / f"cv_results_{k}.csv") for k in KEYS}
preds = pd.read_parquet(BASELINES_RESULTS_DIR / "val_predictions.parquet")
eda_summary = json.loads((EDA_DIR / "eda_summary.json").read_text(encoding="utf-8"))
baseline_results = pd.read_csv(BASELINES_RESULTS_DIR / "baseline_results.csv", encoding="utf-8")
exp_log = pd.read_csv(EXPERIMENTS_LOG, encoding="utf-8")

# The saved predictions must line up with the validation split row by row.
assert preds["review_id"].tolist() == val["review_id"].tolist()
assert preds["label"].to_numpy().tolist() == val["label"].to_numpy().tolist()
y_val = val["label"].to_numpy()
summary: dict = {"n_train": len(train), "n_val": len(val)}

print(f"train={train.shape}, val={val.shape}, val predictions={preds.shape}")
display(baseline_results.drop(columns=["best_params"]))

# %%
md(
    f"**Answer.** All 2A artefacts are present. Validation set: {len(val):,} reviews "
    f"({int(y_val.sum()):,} positive / {int((1 - y_val).sum()):,} negative). Headline: best "
    f"validation F1 is {baseline_results['val_f1'].max():.4f} "
    f"({baseline_results.loc[baseline_results['val_f1'].idxmax(), 'display_name']}); the "
    f"{len(exp_log[exp_log['phase'].astype(str) == '2'])} Phase 2 runs are in the experiments log."
)

# %% [markdown]
# ## 1. Method recap
#
# **Question:** exactly what were the baselines trained on, and how were they tuned?
#
# **Preprocessing — `clean_classical(text)`** (TF-IDF input only; BERT will see `text_clean`):
# the raw review is lower-cased, contractions are expanded (`n't` → `not`), everything except
# letters is dropped, single-letter tokens and the contraction fragments `ve`, `re`, `ll` are
# removed, and scikit-learn's English stop words are removed **except the negations**
# (`no, not, nor, never, none, nothing, nobody, nowhere, neither, cannot`), which always survive.
# The saved pipelines therefore expect already-cleaned text as input.
#
# **TF-IDF** (`TfidfVectorizer`), shared by all three models — see the settings table below.
# **Models:** Multinomial NB, Logistic Regression (liblinear), Linear SVM (`LinearSVC`).
# **CV protocol:** 5-fold stratified CV (shuffle, seed 42) on the *train* split only, grid search
# over the grids below, selection by binary F1 (positive = 1), refit on the full train split.
# The validation split is used only to report the already-selected models.

# %%
vec = {k: (str(v) if not isinstance(v, (int, float, bool, str)) else v)
       for k, v in bl.VECTORIZER_DEFAULTS.items()}
display(pd.DataFrame({"TF-IDF setting": list(vec), "value": list(vec.values())}).set_index("TF-IDF setting"))
grids = pd.DataFrame({
    "model": [NAMES[k] for k in KEYS],
    "grid": [{p.split("__")[1]: v for p, v in bl.PARAM_GRIDS[k].items()} for k in KEYS],
    "n_configs": [int(np.prod([len(v) for v in bl.PARAM_GRIDS[k].values()])) for k in KEYS],
})
display(grids.set_index("model"))
best_params = pd.DataFrame({
    "model": [NAMES[k] for k in KEYS],
    **{
        p.split("__")[1]: [results[k]["best_params"].get(p, "—") for k in KEYS]
        for p in ["tfidf__ngram_range", "clf__alpha", "clf__C"]
    },
}).set_index("model")
display(best_params)
summary["best_params"] = {k: results[k]["best_params"] for k in KEYS}
summary["grids"] = {k: {p: [list(x) if isinstance(x, tuple) else x for x in v]
                        for p, v in bl.PARAM_GRIDS[k].items()} for k in KEYS}

# %%
md(
    "**Answer.** Three TF-IDF models on `clean_classical` text (negations preserved); the grids have "
    + " / ".join(f"{int(grids.loc[grids['model'] == NAMES[k], 'n_configs'].iloc[0])}" for k in KEYS)
    + " configurations (NB / LR / SVM: 2 ngram ranges × 3–4 regularisation values), scored by "
    "5-fold stratified CV F1 on train. Selected: "
    + "; ".join(
        f"{NAMES[k]} → ngram {tuple(results[k]['best_params']['tfidf__ngram_range'])}, "
        f"{'alpha' if k == 'nb' else 'C'} = "
        f"{results[k]['best_params']['clf__alpha' if k == 'nb' else 'clf__C']}"
        for k in KEYS
    )
    + "."
)

# %% [markdown]
# ## 2. Cross-validation results
#
# **Question:** how well do the selected configurations do in CV, how large is the train-vs-CV
# gap (overfitting), and do bigrams help?

# %%
rows, ngrams = [], {}
for k in KEYS:
    df = cv[k]
    b = df.loc[df["rank_test_f1"] == 1].iloc[0]  # the config chosen by refit="f1"
    assert round(b["mean_test_f1"], 4) == results[k]["cv_f1_mean"]
    ngrams[k] = bl.ngram_gain(df)
    rows.append({
        "model": NAMES[k],
        "CV F1": f"{b['mean_test_f1']:.4f} ± {b['std_test_f1']:.4f}",
        "CV accuracy": f"{b['mean_test_accuracy']:.4f} ± {b['std_test_accuracy']:.4f}",
        "train F1 (in-fold)": round(b["mean_train_f1"], 4),
        "train − CV F1": round(b["mean_train_f1"] - b["mean_test_f1"], 4),
        "train − CV acc": round(b["mean_train_accuracy"] - b["mean_test_accuracy"], 4),
    })
    summary.setdefault("cv", {})[k] = {
        "cv_f1_mean": b["mean_test_f1"], "cv_f1_std": b["std_test_f1"],
        "cv_acc_mean": b["mean_test_accuracy"], "cv_acc_std": b["std_test_accuracy"],
        "train_f1_mean": b["mean_train_f1"], "train_acc_mean": b["mean_train_accuracy"],
        "gap_f1": b["mean_train_f1"] - b["mean_test_f1"],
        "gap_acc": b["mean_train_accuracy"] - b["mean_test_accuracy"],
        "ngram": ngrams[k],
    }
display(pd.DataFrame(rows).set_index("model"))
display(pd.DataFrame(ngrams).T.rename(columns={
    "best_unigram_f1": "best CV F1 (1,1)", "best_bigram_f1": "best CV F1 (1,2)",
    "gain": "bigram gain (F1 pts)"}).round(4))
show(bl.plot_cv_scores(cv, BASELINES_FIGURES_DIR / "01_cv_scores.png"))

# %%
c = summary["cv"]
gains = {k: c[k]["ngram"]["gain"] for k in KEYS}
md(
    "**Answer.** Best CV F1: " + ", ".join(f"{NAMES[k]} {c[k]['cv_f1_mean']:.4f} ± {c[k]['cv_f1_std']:.4f}" for k in KEYS)
    + f". **Bigrams {'help' if all(g > 0 for g in gains.values()) else 'do not consistently help'}**: "
    "best bigram-vs-unigram CV F1 gain is "
    + ", ".join(f"{NAMES[k]} {gains[k] * 100:+.2f} pts" for k in KEYS)
    + f" (fold std is ≈ {np.mean([c[k]['cv_f1_std'] for k in KEYS]) * 100:.2f} pts, so compare gains "
    "with that scale). **Overfitting indicator:** mean train-minus-CV F1 for the selected configs is "
    + ", ".join(f"{NAMES[k]} {c[k]['gap_f1'] * 100:.1f} pts" for k in KEYS)
    + " — the models fit the training folds noticeably better than held-out folds, "
    "with NB the least overfitted and LR the most."
    if c["nb"]["gap_f1"] < c["svm"]["gap_f1"] < c["lr"]["gap_f1"] else
    "**Answer.** Best CV F1: " + ", ".join(f"{NAMES[k]} {c[k]['cv_f1_mean']:.4f} ± {c[k]['cv_f1_std']:.4f}" for k in KEYS)
    + ". Bigram gains (best-vs-best CV F1): " + ", ".join(f"{NAMES[k]} {gains[k] * 100:+.2f} pts" for k in KEYS)
    + ". Mean train-minus-CV F1 gap: " + ", ".join(f"{NAMES[k]} {c[k]['gap_f1'] * 100:.1f} pts" for k in KEYS) + "."
)

# %% [markdown]
# ## 3. Validation performance
#
# **Question:** how do the three selected models perform on the held-out validation split?

# %%
val_metrics = {k: results[k]["val_metrics"] for k in KEYS}
metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
vm = pd.DataFrame({NAMES[k]: {m: val_metrics[k][m] for m in metric_names} for k in KEYS}).T
display(vm)
# consistency with the 2A CSV
for _, r in baseline_results.iterrows():
    for m in metric_names:
        assert abs(r[f"val_{m}"] - val_metrics[r["model"]][m]) < 1e-9, (r["model"], m)
# the JSON metrics must also be reproducible from the saved predictions
for k in KEYS:
    re = ev.classification_metrics(y_val, preds[f"pred_{k}"], preds[f"score_{k}"])
    assert all(abs(re[m] - val_metrics[k][m]) < 1e-9 for m in metric_names), k
summary["val"] = {k: {**{m: val_metrics[k][m] for m in metric_names},
                      "confusion_matrix": val_metrics[k]["confusion_matrix"]} for k in KEYS}
best = max(KEYS, key=lambda k: val_metrics[k]["f1"])  # picked in code, by validation F1
summary["best_baseline"] = best

show(ev.plot_metric_comparison({k: val_metrics[k] for k in KEYS}, BASELINES_FIGURES_DIR / "02_val_metrics.png"))
show(ev.plot_confusion_matrices({k: val_metrics[k]["confusion_matrix"] for k in KEYS},
                                BASELINES_FIGURES_DIR / "03_confusion_matrices.png"))
show(ev.plot_roc_curves(y_val, {k: preds[f"score_{k}"] for k in KEYS},
                        BASELINES_FIGURES_DIR / "04_roc_curves.png"))

# %%
v = summary["val"]
order = sorted(KEYS, key=lambda k: -v[k]["f1"])
md(
    "**Answer.** Ranking by validation F1: "
    + " > ".join(f"{NAMES[k]} ({v[k]['f1']:.4f})" for k in order)
    + f". Accuracy {min(v[k]['accuracy'] for k in KEYS):.4f}–{max(v[k]['accuracy'] for k in KEYS):.4f}, "
    f"ROC-AUC {min(v[k]['roc_auc'] for k in KEYS):.4f}–{max(v[k]['roc_auc'] for k in KEYS):.4f}. "
    "All three models have recall above precision (they lean towards predicting *positive*: "
    + ", ".join(f"{NAMES[k]} {v[k]['recall']:.3f} vs {v[k]['precision']:.3f}" for k in KEYS)
    + ") — the false-positive cell is larger than the false-negative cell in each confusion matrix."
    if all(v[k]["recall"] > v[k]["precision"] for k in KEYS) else
    "**Answer.** Ranking by validation F1: " + " > ".join(f"{NAMES[k]} ({v[k]['f1']:.4f})" for k in order) + "."
)

# %% [markdown]
# ## 4. Are the differences real?
#
# **Question:** are the validation differences between models statistically distinguishable, given
# that validation has only ~2.5k reviews? Exact McNemar test on paired correctness
# (b = first model right & second wrong, c = first wrong & second right;
# two-sided `binomtest(min(b, c), b + c, 0.5)`).

# %%
pairs = [("lr", "svm"), ("lr", "nb"), ("svm", "nb")]
mc, rows = {}, []
for a, b_ in pairs:
    r = ev.mcnemar_exact(y_val, preds[f"pred_{a}"], preds[f"pred_{b_}"])
    mc[f"{a}_vs_{b_}"] = r
    rows.append({"comparison": f"{a.upper()} vs {b_.upper()}", "b": r["b"], "c": r["c"],
                 "discordant": r["n_discordant"], "p-value": round(r["p_value"], 4),
                 "significant at 0.05": r["p_value"] < 0.05})
display(pd.DataFrame(rows).set_index("comparison"))
agree = ev.agreement_stats(y_val, {k: preds[f"pred_{k}"].to_numpy() for k in KEYS})
display(pd.DataFrame({
    "% all three agree": [round(agree["pct_agree"], 2)],
    "n agree": [agree["n_agree"]],
    "accuracy when agreed": [round(agree["acc_agreed"], 4)],
    "n disagree": [agree["n_disagree"]],
    "mean model accuracy when disagreed": [round(agree["acc_disagreed_mean_model"], 4)],
}))
summary["mcnemar"] = mc
summary["agreement"] = agree

# %%
sig = [k for k, r in mc.items() if r["p_value"] < 0.05]
nsig = [k for k, r in mc.items() if r["p_value"] >= 0.05]
fmt = lambda k: k.replace("_vs_", " vs ").upper()
md(
    "**Answer.** At α = 0.05: "
    + (("distinguishable: " + ", ".join(f"{fmt(k)} (p = {mc[k]['p_value']:.4f})" for k in sig) + "; ") if sig else "no pair is distinguishable; ")
    + (("not distinguishable: " + ", ".join(f"{fmt(k)} (p = {mc[k]['p_value']:.4f})" for k in nsig) + ". ") if nsig else ". ")
    + f"The three models give the same label on {agree['pct_agree']:.1f}% of validation reviews "
    f"({agree['n_agree']:,} of {agree['n']:,}); accuracy there is {agree['acc_agreed']:.4f}, versus a "
    f"mean single-model accuracy of {agree['acc_disagreed_mean_model']:.4f} on the {agree['n_disagree']:,} "
    "reviews where they disagree. Caveats: validation has only "
    f"{len(val):,} reviews, three tests were run without multiplicity correction, and a non-significant "
    "result means 'not distinguishable on this sample', not 'equal'."
)

# %% [markdown]
# ## 5. What does the linear model learn?
#
# **Question:** which features drive Logistic Regression, do they agree with the EDA's distinctive
# words, and does it use negation features?

# %%
top_lr = pd.read_csv(BASELINES_RESULTS_DIR / "top_features_lr.csv", encoding="utf-8")
show(bl.plot_top_coefficients(top_lr, BASELINES_FIGURES_DIR / "05_lr_top_coefficients.png", "lr", 25))

lr_pipe = joblib.load(BASELINES_MODELS_DIR / "lr.joblib")
names = lr_pipe.named_steps["tfidf"].get_feature_names_out()
coef = np.ravel(lr_pipe.named_steps["clf"].coef_)
all_coef = pd.DataFrame({"feature": names, "coefficient": coef})
all_coef["abs"] = all_coef["coefficient"].abs()

# overlap with the EDA distinctive words (top-20 per class)
eda_pos = [d["word"] for d in eda_summary["distinctive_words"]["positive"][:20]]
eda_neg = [d["word"] for d in eda_summary["distinctive_words"]["negative"][:20]]
lr_pos = top_lr[top_lr["direction"] == "positive"]["feature"].head(20).tolist()
lr_neg = top_lr[top_lr["direction"] == "negative"]["feature"].head(20).tolist()
ov_pos = [w for w in lr_pos if w in set(eda_pos)]
ov_neg = [w for w in lr_neg if w in set(eda_neg)]
print(f"Positive overlap ({len(ov_pos)}/20): {ov_pos}")
print(f"Negative overlap ({len(ov_neg)}/20): {ov_neg}")

# negation features among the top 100 by |coefficient|
top100 = all_coef.nlargest(100, "abs")
neg_feats = top100[top100["feature"].str.split().apply(lambda ts: any(t in NEGATIONS for t in ts))]
neg_feats = neg_feats[["feature", "coefficient"]].reset_index(drop=True)
print(f"\nFeatures containing a negation word among the top 100 by |coef|: {len(neg_feats)}")
display(neg_feats.round(4))
n_bigram_top100 = int(top100["feature"].str.contains(" ").sum())
summary["lr_features"] = {
    "n_features": len(all_coef),
    "overlap_positive": ov_pos, "overlap_negative": ov_neg,
    "n_overlap_positive": len(ov_pos), "n_overlap_negative": len(ov_neg),
    "negation_features_top100": neg_feats.to_dict("records"),
    "n_negation_features_top100": len(neg_feats),
    "n_bigrams_top100": n_bigram_top100,
    "top_positive": top_lr[top_lr["direction"] == "positive"]["feature"].head(10).tolist(),
    "top_negative": top_lr[top_lr["direction"] == "negative"]["feature"].head(10).tolist(),
}

# %%
lf = summary["lr_features"]
md(
    f"**Answer.** The strongest positive features are {', '.join(f'`{w}`' for w in lf['top_positive'][:6])}; "
    f"the strongest negative ones are {', '.join(f'`{w}`' for w in lf['top_negative'][:6])}. "
    f"Overlap with the EDA's top-20 distinctive words: {lf['n_overlap_positive']}/20 positive "
    f"({', '.join(ov_pos) or 'none'}) and {lf['n_overlap_negative']}/20 negative "
    f"({', '.join(ov_neg) or 'none'}). "
    f"Of the top 100 features by |coefficient|, {lf['n_negation_features_top100']} contain a negation word"
    + (": " + ", ".join(f"`{r['feature']}` ({r['coefficient']:+.2f})" for r in lf["negation_features_top100"]) if lf["n_negation_features_top100"] else " (none)")
    + f". {lf['n_bigrams_top100']} of the top 100 are bigrams."
)

# %% [markdown]
# ## 6. Where do baselines fail?
#
# **Question:** what do the most confident mistakes of the best baseline (by validation F1, chosen in
# code) look like?

# %%
best = summary["best_baseline"]
score_col, pred_col = f"score_{best}", f"pred_{best}"
ex = val[["review_id", "text_clean", "label"]].copy()
ex["pred"] = preds[pred_col].to_numpy()
ex["score"] = preds[score_col].to_numpy()
fp, fn = ev.most_confident_errors(ex, n=5)
n_fp, n_fn = int(((ex["label"] == 0) & (ex["pred"] == 1)).sum()), int(((ex["label"] == 1) & (ex["pred"] == 0)).sum())


def show_errors(df: pd.DataFrame, title: str) -> None:
    md(f"**{title}** ({NAMES[best]}; score = positive-class score from the model)")
    out = df.copy()
    out["text_clean"] = out["text_clean"].str.slice(0, 600) + out["text_clean"].str.len().gt(600).map({True: " […]", False: ""})
    out["score"] = out["score"].round(3)
    display(out[["review_id", "label", "pred", "score", "text_clean"]].reset_index(drop=True))


show_errors(fp, "5 most confident false positives (true = negative, predicted = positive)")
show_errors(fn, "5 most confident false negatives (true = positive, predicted = negative)")
summary["errors"] = {
    "model": best, "n_false_positive": n_fp, "n_false_negative": n_fn,
    "fp_top5": [{"review_id": r.review_id, "score": r.score} for r in fp.itertuples()],
    "fn_top5": [{"review_id": r.review_id, "score": r.score} for r in fn.itertuples()],
}

# %%
md(
    f"**Answer.** {NAMES[best]} makes {n_fp} false positives and {n_fn} false negatives on "
    f"validation ({n_fp + n_fn} errors of {len(val):,}). The ten most confident errors "
    f"have scores from {fp['score'].max():.2f} (false positive) down to {fn['score'].min():.2f} "
    f"(false negative); every one has |score| ≥ {min(fp['score'].min(), -fn['score'].max()):.2f}, i.e. "
    "near or beyond the SVM margin (±1), so these are confidently wrong, not borderline cases."
)

# %% [markdown]
# **Qualitative reading of 10 examples — not a measured result.** Only the first 600 characters of
# each review were read (plus the label), so these are impressions, not counts:
#
# - **Probable label noise.** False positive `train_05113` is an enthusiastic fan review ("one of
#   the best … I love the five episodes … great person", only a 10/10 withheld) labelled negative,
#   and false negative `train_22259` ("Bad acting, bad direction … How dumb is that?") is labelled
#   positive. Either the label or the review is off, so part of the "error" is not the model's.
# - **Negative words used descriptively / ironically / defensively.** `train_18154` ("the
#   animation is horrible, but yes, that's the point … no redeeming qualities whatsoever") and
#   `train_23313` (defends a "cheesy low-budget" film while listing "bad acting, bad dialogue")
#   are positive reviews full of negative vocabulary; a bag of words has no way to see the irony
#   or the stance.
# - **Mixed / contrastive reviews.** `train_11706` ("kind of nice … it would have been fantastic if
#   …"), `train_22103` (praises the actress elsewhere, criticises her performance here) and
#   `train_00098` ("I loved 'Dancer in the Night' … too dry … did not survive well") mix praise and
#   criticism, and the linear model sums the evaluative words instead of following the argument.
# - **Comparison to other works.** `train_18217` (new Blackadder cast vs the earlier one),
#   `train_00098` and `train_11706` (compared with *Leon*) praise or criticise *other* films
#   inside the review.
# - **Plot summary / promotional prose.** `train_03641` is mostly a synopsis in advertising
#   language ("epic", "legends") with little opinion.
# - **Possible label noise or a late turn.** The visible part of `train_08197` (label negative)
#   praises how the film captures the city; with only 600 characters shown we cannot tell whether
#   the review turns negative later or the label is off.
# - **Negation appears in most excerpts, but its causal role is unmeasured.** Negation tokens or
#   litotes occur in many of the ten ("no redeeming qualities whatsoever", "will not get",
#   "don't get it", "not a gorefest", "isn't so bad", "not enduring", "nothing less than a
#   masterpiece", "cannot stay indifferent"). In the false negatives these push towards the
#   negative class (LR gives `no`, `not`, `nothing` coefficients of -5.4 to -6.6), and phrases like
#   "isn't so bad" or "nothing less than a masterpiece" are litotes that a bag of words cannot
#   read as praise. Whether negation *caused* any of these errors is not measured here.

# %% [markdown]
# ## 7. Accuracy by review length
#
# **Question:** does accuracy depend on review length? (BERT tokens, `bert-base-uncased` fast
# tokenizer on `text_clean`, special tokens included, no truncation, single process.)

# %%
lengths = token_lengths(val["text_clean"].tolist())
bucket_tbl = ev.accuracy_by_bucket(y_val, {k: preds[f"pred_{k}"].to_numpy() for k in KEYS}, lengths)
display(bucket_tbl.pivot(index="bucket", columns="model", values="accuracy")
        .loc[ev.bucket_labels(), KEYS].join(
            bucket_tbl.drop_duplicates("bucket").set_index("bucket")["n"]).round(4))
show(ev.plot_accuracy_by_bucket(bucket_tbl, BASELINES_FIGURES_DIR / "06_accuracy_by_length.png"))
pct_over = {t: float(100 * (lengths > t).mean()) for t in (256, 512)}
summary["length"] = {
    "pct_val_over_256": pct_over[256], "pct_val_over_512": pct_over[512],
    "median_tokens": float(np.median(lengths)),
    "buckets": {b: {"n": int(g["n"].iloc[0]), **{m: float(a) for m, a in zip(g["model"], g["accuracy"])}}
                for b, g in bucket_tbl.groupby("bucket", sort=False)},
}

# %%
L = summary["length"]["buckets"]
_b = summary["best_baseline"]
acc_best = float(np.mean([L[b][_b] for b in L]))
n_small, n_big = min(L[b]["n"] for b in L), max(L[b]["n"] for b in L)
half_small = 100 * 1.96 * np.sqrt(acc_best * (1 - acc_best) / n_small)
half_big = 100 * 1.96 * np.sqrt(acc_best * (1 - acc_best) / n_big)
short, long_ = ev.bucket_labels()[0], ev.bucket_labels()[-1]
md(
    f"**Answer.** Validation lengths: median {summary['length']['median_tokens']:.0f} tokens, "
    f"{pct_over[256]:.1f}% above 256 and {pct_over[512]:.1f}% above 512. Accuracy for "
    f"`{short}` (n = {L[short]['n']}) vs `{long_}` (n = {L[long_]['n']}): "
    + ", ".join(f"{NAMES[k]} {L[short][k]:.3f} vs {L[long_][k]:.3f}" for k in KEYS)
    + f". The lowest-accuracy bucket for {NAMES[summary['best_baseline']]} is "
    f"`{min(L, key=lambda b: L[b][summary['best_baseline']])}` "
    f"({min(L[b][summary['best_baseline']] for b in L):.3f}), so accuracy is not monotone in "
    "length: the longest reviews are not the hardest for TF-IDF. Per-bucket samples are small (see n): the normal-approximation 95% half-width of an "
    f"accuracy of {acc_best:.2f} is ±{half_small:.1f} points at n = {n_small} and ±{half_big:.1f} at n = {n_big}, "
    "so most between-bucket differences are within noise. **Why this matters for Phase 3:** "
    "TF-IDF sees the *whole* review, whereas BERT truncates at 512 (or 256) tokens and discards the "
    f"rest. {pct_over[512]:.1f}% of validation reviews exceed 512 tokens; if BERT is worse on exactly "
    "these long reviews, the table above is the baseline to compare against."
)

# %% [markdown]
# ## 8. Efficiency
#
# **Question:** what do the baselines cost in time and size? (Timings are single-process medians
# recorded by Phase 2A on the machine below.)

# %%
cpu = bl.cpu_name()
eff = pd.DataFrame({
    NAMES[k]: {
        "train time (s)": results[k]["timing"]["train_time_s"],
        "preprocess ms / 1k reviews": results[k]["timing"]["preprocess_ms_per_1k"],
        "predict ms / 1k reviews": results[k]["timing"]["predict_ms_per_1k"],
        "total ms / 1k reviews": results[k]["timing"]["total_ms_per_1k"],
        "model size (MB)": results[k]["model_size_mb"],
        "vocabulary size": int(results[k]["vocab_size"]),
    }
    for k in KEYS
}).T.astype({"vocabulary size": int})
display(eff)
print(f"CPU: {cpu}  (2A recorded: {results['svm']['cpu']})")
summary["efficiency"] = {
    "cpu": cpu,
    **{k: {**results[k]["timing"], "model_size_mb": results[k]["model_size_mb"],
           "vocab_size": results[k]["vocab_size"]} for k in KEYS},
}
for k in KEYS:
    summary["efficiency"][k].pop("final_fit_warnings", None)

# %%
E = summary["efficiency"]
md(
    f"**Answer.** On a {cpu}, training takes {min(E[k]['train_time_s'] for k in KEYS):.1f}–"
    f"{max(E[k]['train_time_s'] for k in KEYS):.1f} s, scoring costs "
    f"{min(E[k]['total_ms_per_1k'] for k in KEYS):.0f}–{max(E[k]['total_ms_per_1k'] for k in KEYS):.0f} ms per 1k "
    f"reviews (cleaning + predict, CPU) and models are only "
    f"{min(E[k]['model_size_mb'] for k in KEYS):.1f}–{max(E[k]['model_size_mb'] for k in KEYS):.1f} MB. "
    "In Phase 4 these will be compared against BERT's GPU fine-tuning time, inference ms per 1k "
    "reviews and checkpoint size (bert-base is expected to be around 440 MB; to be measured in Phase 4)."
)

# %% [markdown]
# ## 9. Findings & implications

# %%
findings = bl.findings_markdown(summary)
md(findings)

# %%
(BASELINES_RESULTS_DIR / "baselines_findings.md").write_text(findings, encoding="utf-8", newline="\n")
save_json(summary, BASELINES_RESULTS_DIR / "baselines_summary.json")
print("saved:", BASELINES_RESULTS_DIR / "baselines_findings.md", BASELINES_RESULTS_DIR / "baselines_summary.json")
