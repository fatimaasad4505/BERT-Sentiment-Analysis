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
# # Phase 4B — Test evaluation and error analysis
#
# The 25,000-review test split was scored **once** in Phase 4A (`src/test_eval.py`). This notebook only
# *reads* the saved predictions and result files and analyses them. **Nothing is trained, no model is
# loaded, no new prediction is made, and no 4A result file is changed.** The test text is loaded with
# `load_splits(("test",))` for reading and display only. Logic lives in `src/evaluate.py` and
# `src/error_analysis.py` (4C: `src/explain.py`, `src/robustness.py`, whose outputs in `results/explain/` are only read here); every number in the "Answer" cells is computed here and saved to
# `results/test/evaluation_summary.json`.

# %% [markdown]
# ## 0. Setup
#
# **Question:** are all 4A artefacts present, and do the saved predictions line up with the test split on
# `review_id` and label?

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
from sklearn.metrics import accuracy_score, f1_score
from transformers import set_seed

from src import error_analysis as ea
from src import evaluate as ev
from src import explain as xp
from src.config import (
    BERT_RESULTS_DIR,
    EXPLAIN_RESULTS_DIR,
    MODEL_DISPLAY_NAMES,
    PHASE4_MODELS,
    SEED,
    TEST_DONE_MARKER,
    TEST_FIGURES_DIR,
    TEST_RESULTS_DIR,
    ensure_dirs,
)
from src.data import load_splits
from src.eda import save_json, set_style

random.seed(SEED)
np.random.seed(SEED)
set_seed(SEED)
ensure_dirs()
set_style()
pd.set_option("display.max_colwidth", 700)
pd.set_option("display.width", 200)

R, FIG = TEST_RESULTS_DIR, TEST_FIGURES_DIR
MODELS = list(PHASE4_MODELS)
NAME = MODEL_DISPLAY_NAMES
S: dict = {}  # evaluation_summary.json: every number used in the findings


def md(text: str) -> None:
    """Render a markdown string."""
    display(Markdown(text))


def show(path: Path) -> None:
    """Display a saved figure."""
    display(Image(filename=str(path)))


def pstr(p: float) -> str:
    """p-value as short scientific text (the JSON rounds floats to 4 decimals)."""
    return f"{p:.1e}" if p < 1e-4 else f"{p:.4f}"


def trunc(text: str, n: int = 500) -> str:
    return text if len(text) <= n else text[:n].rstrip() + " …"


required = ["protocol.md", "validation_reproduction.json", "test_predictions.parquet",
            "test_metrics.csv", "test_metrics.json", "significance.csv", "significance.json",
            "overlap_sensitivity.csv", "efficiency.csv", "TEST_EVAL_DONE.json",
            "error_sample.csv", "error_tags.csv"]
missing = [f for f in required if not (R / f).exists()]
assert not missing, f"missing result files: {missing}"
assert TEST_DONE_MARKER.exists()

preds = pd.read_parquet(R / "test_predictions.parquet")
metrics = pd.read_csv(R / "test_metrics.csv", encoding="utf-8")
metrics_json = json.loads((R / "test_metrics.json").read_text(encoding="utf-8"))["models"]
sig = pd.read_csv(R / "significance.csv", encoding="utf-8")
overlap = pd.read_csv(R / "overlap_sensitivity.csv", encoding="utf-8")
eff = pd.read_csv(R / "efficiency.csv", encoding="utf-8")
done = json.loads(TEST_DONE_MARKER.read_text(encoding="utf-8"))
gate = json.loads((R / "validation_reproduction.json").read_text(encoding="utf-8"))
error_sample = pd.read_csv(R / "error_sample.csv", encoding="utf-8")
tags = pd.read_csv(R / "error_tags.csv", encoding="utf-8", keep_default_na=False)

# test text for reading/display only, joined on review_id (never by position)
test_df = load_splits(("test",))["test"][["review_id", "text", "text_clean", "label"]]
joined = preds.merge(test_df, on="review_id", how="outer", suffixes=("", "_split"), indicator=True)
assert len(preds) == len(test_df) == 25_000 and (joined["_merge"] == "both").all()
assert preds["review_id"].is_unique
assert (joined["label"] == joined["label_split"]).all()
text_of = test_df.set_index("review_id")["text_clean"]

# the saved predictions reproduce the 4A metrics table exactly
for m in MODELS:
    row = metrics.set_index("model").loc[m]
    assert round(accuracy_score(preds["label"], preds[f"pred_{m}"]), 4) == row["accuracy"], m
    assert round(f1_score(preds["label"], preds[f"pred_{m}"]), 4) == row["f1"], m

md(f"All 25,000 `review_id`s and labels match the test split. Recomputed accuracy and F1 of all "
   f"{len(MODELS)} models equal `test_metrics.csv` (4 decimals).")
display(metrics)

# %% [markdown]
# **Answer (0).** All 12 input files exist, the 25,000 ids and labels in `test_predictions.parquet` equal
# the test split, and accuracy/F1 recomputed from the saved predictions equal `test_metrics.csv`. The
# analysis below therefore describes exactly what 4A measured.

# %% [markdown]
# ## 1. Protocol recap
#
# **Question:** what exactly was evaluated, how, and did the validation gate pass before the test split
# was touched?

# %%
S["protocol"] = {
    "n_test": len(preds),
    "gate_passed": bool(gate["passed"]),
    "gate_min_agreement": min(m["agreement"] for m in gate["models"]),
    "forced_rerun": bool(done["forced_rerun"]),
    "gpu": done["gpu"],
    "cpu": done["cpu"],
    "bert_run_id": done["run_ids"]["bert"],
    "distilbert_run_id": done["run_ids"]["distilbert"],
    "n_overlap_rows": int(preds["in_train_overlap"].sum()),
}
P = S["protocol"]
md(f"""
- **Scored once.** `TEST_EVAL_DONE.json` written {done['timestamp_utc'][:19]} UTC (commit `{done['git_commit']}`);
  forced re-run: **{P['forced_rerun']}**.
- **Five frozen models:** TF-IDF + Naive Bayes, Logistic Regression, Linear SVM (input `clean_classical(text)`),
  and DistilBERT and BERT-base (input `text_clean`, `max_len` 256, `head_tail` truncation = first 64 + last 190 tokens,
  fp16 on the GPU). BERT run: `{P['bert_run_id']}`; DistilBERT run: `{P['distilbert_run_id']}`.
- **Decision rule, fixed in advance:** transformers predict positive iff `prob_pos ≥ 0.5`; baselines use their own `predict`; no threshold tuning.
- **Validation gate:** passed = **{P['gate_passed']}** (minimum agreement of re-computed vs stored validation predictions: {P['gate_min_agreement']:.4f}).
- **Hardware:** {done['gpu']} (GPU) and {done['cpu']} (CPU timings).
- **Overlap:** {P['n_overlap_rows']} test reviews also occur in train/val (kept in all headline numbers; see section 8 for the sensitivity check).
""")

# %% [markdown]
# **Answer (1).** The test set was scored one time with five frozen models under a decision rule written down
# before the run; the validation gate passed first, so the test numbers below can be trusted as a
# faithful reproduction of the saved models.

# %% [markdown]
# ## 2. Final model comparison
#
# **Question:** which model is best on the test set, by how much does it beat the best baseline, and were the
# project's success criteria met?

# %%
m = metrics.set_index("model")
tbl = pd.DataFrame({
    "Model": [NAME[k] for k in MODELS],
    "Accuracy [95% CI]": [f"{m.loc[k, 'accuracy']:.4f} [{m.loc[k, 'accuracy_ci_low']:.4f}, {m.loc[k, 'accuracy_ci_high']:.4f}]" for k in MODELS],
    "Precision": [m.loc[k, "precision"] for k in MODELS],
    "Recall": [m.loc[k, "recall"] for k in MODELS],
    "F1 [95% CI]": [f"{m.loc[k, 'f1']:.4f} [{m.loc[k, 'f1_ci_low']:.4f}, {m.loc[k, 'f1_ci_high']:.4f}]" for k in MODELS],
    "ROC-AUC": [m.loc[k, "roc_auc"] for k in MODELS],
}).set_index("Model")
display(tbl)

S["test"] = {k: {c: float(m.loc[k, c]) for c in ["accuracy", "accuracy_ci_low", "accuracy_ci_high", "precision",
                                                    "recall", "f1", "f1_ci_low", "f1_ci_high", "roc_auc"]} for k in MODELS}
best_base = max(["nb", "lr", "svm"], key=lambda k: m.loc[k, "f1"])
winner = max(MODELS, key=lambda k: m.loc[k, "f1"])
S["comparison"] = {
    "winner": winner,
    "best_baseline": best_base,
    "f1_margin_over_best_baseline": float(m.loc[winner, "f1"] - m.loc[best_base, "f1"]),
    "acc_margin_over_best_baseline": float(m.loc[winner, "accuracy"] - m.loc[best_base, "accuracy"]),
    "lr_accuracy_in_0.88_0.90": bool(0.88 <= m.loc["lr", "accuracy"] <= 0.90),
    "bert_accuracy_ge_0.93": bool(m.loc["bert", "accuracy"] >= 0.93),
    "n_bert_fp": int(metrics_json["bert"]["confusion_matrix"][0][1]),
    "n_bert_fn": int(metrics_json["bert"]["confusion_matrix"][1][0]),
}
S["comparison"]["n_bert_errors"] = S["comparison"]["n_bert_fp"] + S["comparison"]["n_bert_fn"]

p1 = ev.plot_metric_comparison({k: S["test"][k] for k in MODELS}, FIG / "01_test_metrics.png",
                               y_min=0.82, title="Test metrics by model (25,000 reviews)")
p2 = ev.plot_confusion_matrices({k: metrics_json[k]["confusion_matrix"] for k in MODELS}, FIG / "02_confusion_matrices.png",
                                title="Test confusion matrices (counts and row %)")
p3 = ev.plot_roc_curves(preds["label"], {k: preds[f"score_{k}"] for k in MODELS}, FIG / "03_roc_curves.png",
                        title="Test ROC curves")
for p in (p1, p2, p3):
    show(p)

# %% [markdown]
# **Answer (2).**

# %%
C = S["comparison"]
md(f"""
**{NAME[C['winner']]}** is best on every metric: accuracy {S['test']['bert']['accuracy']:.4f}
[{S['test']['bert']['accuracy_ci_low']:.4f}, {S['test']['bert']['accuracy_ci_high']:.4f}], F1 {S['test']['bert']['f1']:.4f}
[{S['test']['bert']['f1_ci_low']:.4f}, {S['test']['bert']['f1_ci_high']:.4f}], ROC-AUC {S['test']['bert']['roc_auc']:.4f}.
The best baseline is {NAME[C['best_baseline']]} (F1 {S['test']['svm']['f1']:.4f}), so BERT leads by
**{C['f1_margin_over_best_baseline']:.4f} F1** and {C['acc_margin_over_best_baseline']:.4f} accuracy; the confidence
intervals do not overlap. **Success criteria:** Logistic Regression accuracy {S['test']['lr']['accuracy']:.4f}
(target about 0.88–0.90): **{'met' if C['lr_accuracy_in_0.88_0.90'] else 'not met'}**; BERT accuracy
{S['test']['bert']['accuracy']:.4f} (target ≥ 0.93): **{'met' if C['bert_accuracy_ge_0.93'] else 'not met'}**.
BERT makes {C['n_bert_fp']} false positives and {C['n_bert_fn']} false negatives ({C['n_bert_errors']} errors in total);
its recall ({S['test']['bert']['recall']:.4f}) is higher than its precision ({S['test']['bert']['precision']:.4f}), i.e. it leans
towards predicting "positive".
""")

# %% [markdown]
# ## 3. Is BERT really better, and did validation predict the test?
#
# **Question:** which differences are statistically significant at α = 0.05, and how much did each model's
# score change from validation to test? (Phase 3 warned that BERT's validation score is slightly optimistic
# because validation chose its truncation strategy.)

# %%
sig_show = sig.copy()
display(sig_show[sig_show["kind"] == "mcnemar_exact"][
    ["comparison", "b_bert_only_correct", "c_other_only_correct", "n_discordant", "p_value", "p_holm"]
].set_index("comparison").style.format({"p_value": "{:.2e}", "p_holm": "{:.2e}"}))
display(sig_show[sig_show["kind"] == "paired_bootstrap_f1_diff"][
    ["comparison", "point_diff", "mean_diff", "ci_low", "ci_high", "share_le_0"]
].set_index("comparison").round(4))

mc = sig[sig["kind"] == "mcnemar_exact"].set_index("comparison")
bs = sig[sig["kind"] == "paired_bootstrap_f1_diff"].set_index("comparison")
S["significance"] = {
    "holm_p_max": float(mc["p_holm"].max()),
    "holm_p_max_str": pstr(float(mc["p_holm"].max())),
    "all_holm_below_0.05": bool((mc["p_holm"] < 0.05).all()),
    "mcnemar": {c.replace("bert vs ", ""): {"b_bert_only": int(r.b_bert_only_correct), "c_other_only": int(r.c_other_only_correct),
                                            "p_raw_str": pstr(float(r.p_value)), "p_holm_str": pstr(float(r.p_holm))}
                for c, r in mc.iterrows()},
    "boot_bert_minus_svm": {"diff": float(bs.loc["bert - svm", "point_diff"]), "ci_low": float(bs.loc["bert - svm", "ci_low"]),
                            "ci_high": float(bs.loc["bert - svm", "ci_high"])},
    "boot_bert_minus_distilbert": {"diff": float(bs.loc["bert - distilbert", "point_diff"]), "ci_low": float(bs.loc["bert - distilbert", "ci_low"]),
                                   "ci_high": float(bs.loc["bert - distilbert", "ci_high"])},
}
S["val_vs_test"] = {k: {"val_f1": float(m.loc[k, "val_f1"]), "test_f1": float(m.loc[k, "f1"]), "delta_f1": float(m.loc[k, "delta_f1"]),
                        "val_accuracy": float(m.loc[k, "val_accuracy"]), "test_accuracy": float(m.loc[k, "accuracy"]),
                        "delta_accuracy": float(m.loc[k, "delta_accuracy"])} for k in MODELS}
vt = metrics[["model", "val_f1", "f1"]].copy()
show(ea.plot_val_vs_test(vt, FIG / "04_val_vs_test.png"))
display(metrics[["model", "val_accuracy", "accuracy", "delta_accuracy", "val_f1", "f1", "delta_f1"]].set_index("model"))

# %% [markdown]
# **Answer (3).**

# %%
SG, V = S["significance"], S["val_vs_test"]
md(f"""
**Significance.** BERT beats all four other models: every exact McNemar test is significant at α = 0.05 after Holm
adjustment (largest Holm p = {SG['holm_p_max_str']}, against DistilBERT). Against DistilBERT, BERT is right alone on
{SG['mcnemar']['distilbert']['b_bert_only']} reviews and DistilBERT alone on {SG['mcnemar']['distilbert']['c_other_only']}; against the SVM the split is
{SG['mcnemar']['svm']['b_bert_only']} vs {SG['mcnemar']['svm']['c_other_only']} (Holm p = {SG['mcnemar']['svm']['p_holm_str']}). Paired-bootstrap F1 differences:
BERT − SVM = {SG['boot_bert_minus_svm']['diff']:+.4f} [{SG['boot_bert_minus_svm']['ci_low']:.4f}, {SG['boot_bert_minus_svm']['ci_high']:.4f}];
BERT − DistilBERT = {SG['boot_bert_minus_distilbert']['diff']:+.4f} [{SG['boot_bert_minus_distilbert']['ci_low']:.4f}, {SG['boot_bert_minus_distilbert']['ci_high']:.4f}]. Both intervals exclude 0.

**Validation → test (F1).** NB {V['nb']['delta_f1']:+.4f}, LR {V['lr']['delta_f1']:+.4f}, SVM {V['svm']['delta_f1']:+.4f},
DistilBERT {V['distilbert']['delta_f1']:+.4f}, BERT {V['bert']['delta_f1']:+.4f}. The Phase 3 concern that BERT's validation score is
optimistic is **not** borne out: BERT scored *higher* on the test set (F1 {V['bert']['val_f1']:.4f} → {V['bert']['test_f1']:.4f}), as did
DistilBERT, while all three baselines scored lower. No model lost more than 2 points of F1 except Naive Bayes
({V['nb']['delta_f1']:+.4f}, the largest drop). The validation set has only 2,491 reviews, so a change of about one point is within
its sampling noise; the ranking of the models, however, is the same on validation and test.
""")

# %% [markdown]
# ## 4. Accuracy vs cost
#
# **Question:** how much F1 does each step up in model size buy, and what does it cost in CPU time?

# %%
e = eff.set_index("model")
display(eff[["display_name", "train_time_s", "train_hardware", "gpu_ms_per_1k", "cpu_ms_per_1k", "model_size_mb", "n_learned_weights"]].set_index("display_name"))
show(ea.plot_f1_vs_cpu_speed(eff, {k: float(m.loc[k, "f1"]) for k in MODELS}, FIG / "05_f1_vs_cpu_speed.png"))


def step(a: str, b: str) -> dict:
    d_f1 = float(m.loc[b, "f1"] - m.loc[a, "f1"])
    d_ms = float(e.loc[b, "cpu_ms_per_1k"] - e.loc[a, "cpu_ms_per_1k"])
    return {"delta_f1": d_f1, "delta_cpu_ms_per_1k": d_ms, "f1_points_per_extra_cpu_second_per_1k": 100 * d_f1 / (d_ms / 1000),
            "cpu_slowdown_factor": float(e.loc[b, "cpu_ms_per_1k"] / e.loc[a, "cpu_ms_per_1k"])}


S["cost"] = {
    "svm_to_distilbert": step("svm", "distilbert"), "distilbert_to_bert": step("distilbert", "bert"), "svm_to_bert": step("svm", "bert"),
    "cpu_ms_per_review": {k: float(e.loc[k, "cpu_ms_per_1k"] / 1000) for k in MODELS},
    "gpu_ms_per_review": {k: float(e.loc[k, "gpu_ms_per_1k"] / 1000) for k in ("distilbert", "bert")},
    "train_time_s": {k: float(e.loc[k, "train_time_s"]) for k in MODELS},
    "model_size_mb": {k: float(e.loc[k, "model_size_mb"]) for k in MODELS},
}
pd.DataFrame({k: S["cost"][k] for k in ("svm_to_distilbert", "distilbert_to_bert", "svm_to_bert")}).round(4)

# %% [markdown]
# **Answer (4).**

# %%
K = S["cost"]
md(f"""
CPU cost per 1,000 reviews: SVM {e.loc['svm', 'cpu_ms_per_1k']:,.1f} ms, DistilBERT {e.loc['distilbert', 'cpu_ms_per_1k']:,.0f} ms, BERT
{e.loc['bert', 'cpu_ms_per_1k']:,.0f} ms — i.e. {K['cpu_ms_per_review']['svm']:.2f}, {K['cpu_ms_per_review']['distilbert']:.0f} and
{K['cpu_ms_per_review']['bert']:.0f} ms per review. **SVM → DistilBERT** adds {K['svm_to_distilbert']['delta_f1']:.4f} F1 for
{K['svm_to_distilbert']['delta_cpu_ms_per_1k'] / 1000:.1f} extra CPU seconds per 1,000 reviews
(**{K['svm_to_distilbert']['f1_points_per_extra_cpu_second_per_1k']:.3f} F1 points per extra second**, {K['svm_to_distilbert']['cpu_slowdown_factor']:.0f}× slower).
**DistilBERT → BERT** adds {K['distilbert_to_bert']['delta_f1']:.4f} F1 for {K['distilbert_to_bert']['delta_cpu_ms_per_1k'] / 1000:.1f} extra seconds
(**{K['distilbert_to_bert']['f1_points_per_extra_cpu_second_per_1k']:.3f} points per second**, {K['distilbert_to_bert']['cpu_slowdown_factor']:.1f}× slower), so returns diminish steeply.
Overall BERT is {K['svm_to_bert']['cpu_slowdown_factor']:.0f}× slower than the SVM on CPU for +{K['svm_to_bert']['delta_f1']:.4f} F1.

**For the Phase 5 CPU-only demo laptop:** a single review costs about {K['cpu_ms_per_review']['bert']:.0f} ms with BERT and
{K['cpu_ms_per_review']['distilbert']:.0f} ms with DistilBERT on this i7-12700 (timings on a laptop CPU will be slower, not measured here), which is
still interactive for one review at a time. Which model the demo uses is a Phase 5 decision (section 11); the SVM is near-instant
({K['cpu_ms_per_review']['svm']:.2f} ms) if latency on a weaker laptop turns out to matter. Model size is {K['model_size_mb']['bert']:.0f} MB (BERT)
vs {K['model_size_mb']['svm']:.1f} MB (SVM).
""")

# %% [markdown]
# ## 5. Accuracy by review length
#
# **Question:** does BERT's edge over the SVM shrink on the longest reviews, as seen on validation in Phase 3
# (where each bucket held only a few hundred reviews)?

# %%
bucket_tbl = ev.accuracy_by_bucket(preds["label"], {k: preds[f"pred_{k}"] for k in MODELS}, preds["n_tokens"])
show(ev.plot_accuracy_by_bucket(bucket_tbl, FIG / "06_accuracy_by_length.png", title="Test accuracy by review length (25,000 reviews)"))
piv = bucket_tbl.pivot(index="bucket", columns="model", values="accuracy").loc[ev.bucket_labels(), MODELS]
piv.insert(0, "n", bucket_tbl.drop_duplicates("bucket").set_index("bucket")["n"].loc[piv.index])
piv["BERT − SVM"] = piv["bert"] - piv["svm"]
piv["BERT − DistilBERT"] = piv["bert"] - piv["distilbert"]
display(piv.round(4))

# Phase 3 validation gaps (BERT - SVM, points) read from the Phase 3 summary instead of typed in
ph3_buckets = json.loads((BERT_RESULTS_DIR / "bert_summary.json").read_text(encoding="utf-8"))["vs_baselines"]["buckets"]
assert list(ph3_buckets) == list(piv.index)
PH3_GAP = {b: round(float(v["bert_minus_svm_pp"]), 1) for b, v in ph3_buckets.items()}

S["length"] = {
    "n_per_bucket": {b: int(piv.loc[b, "n"]) for b in piv.index},
    "bert_minus_svm": {b: float(piv.loc[b, "BERT − SVM"]) for b in piv.index},
    "bert_minus_distilbert": {b: float(piv.loc[b, "BERT − DistilBERT"]) for b in piv.index},
    "accuracy": {b: {k: float(piv.loc[b, k]) for k in MODELS} for b in piv.index},
    "share_over_256_tokens": float((preds["n_tokens"] > 256).mean()),
    "bert_error_rate_over_256": float((preds["pred_bert"] != preds["label"])[preds["n_tokens"] > 256].mean()),
    "bert_error_rate_le_256": float((preds["pred_bert"] != preds["label"])[preds["n_tokens"] <= 256].mean()),
    "phase3_val_bert_minus_svm_points": PH3_GAP,  # from results/bert/bert_summary.json (vs_baselines.buckets)
}

# %% [markdown]
# **Answer (5).**

# %%
L = S["length"]["bert_minus_svm"]
G3 = S["length"]["phase3_val_bert_minus_svm_points"]
md(f"""
BERT − SVM accuracy gap on the **test** set: ≤128 {100 * L['≤128']:+.1f}, 129–256 {100 * L['129–256']:+.1f}, 257–512 {100 * L['257–512']:+.1f},
>512 {100 * L['>512']:+.1f} points (bucket sizes {S['length']['n_per_bucket']['≤128']:,} / {S['length']['n_per_bucket']['129–256']:,} /
{S['length']['n_per_bucket']['257–512']:,} / {S['length']['n_per_bucket']['>512']:,}). Phase 3 validation reported {G3['≤128']:+.1f} / {G3['129–256']:+.1f} / {G3['257–512']:+.1f} / {G3['>512']:+.1f} points (read from
`results/bert/bert_summary.json`). The **direction is confirmed** — the gap is smallest above 512 tokens, where BERT sees only 254 of the review's tokens — but
the **collapse is not**: with about 10× more reviews per bucket, BERT stays {100 * L['>512']:.1f} points ahead of the SVM above 512 tokens instead of
being level with it, so the validation figure of {G3['>512']:+.1f} was largely small-sample noise. BERT's own error rate is {100 * S['length']['bert_error_rate_over_256']:.1f}%
on reviews above 256 tokens ({100 * S['length']['share_over_256_tokens']:.1f}% of the test set) vs {100 * S['length']['bert_error_rate_le_256']:.1f}% on the rest.
The BERT − SVM gap does not change monotonically with length (largest at 129–256), so length alone does not explain the model difference.
""")

# %% [markdown]
# ## 6. Confidence
#
# **Question:** how confident is BERT when it is wrong, and does accuracy rise with confidence?

# %%
bert_p = preds["score_bert"].to_numpy()
y = preds["label"].to_numpy()
show(ea.plot_confidence_hist(y, bert_p, FIG / "07_confidence_hist.png"))
ct_bert = ea.confidence_table(y, bert_p)
ct_dist = ea.confidence_table(y, preds["score_distilbert"].to_numpy())
md("**BERT**")
display(ct_bert.drop(columns=["lo", "hi"]).round(4))
md("**DistilBERT**")
display(ct_dist.drop(columns=["lo", "hi"]).round(4))

bert_wrong = (bert_p >= 0.5).astype(int) != y
conf = np.maximum(bert_p, 1 - bert_p)
top5 = (preds.assign(conf=conf, pred=(bert_p >= 0.5).astype(int))[bert_wrong]
        .nlargest(5, "conf")[["review_id", "label", "pred", "score_bert", "n_tokens"]])
top5["text_clean (first 500 chars)"] = [trunc(text_of[r]) for r in top5["review_id"]]
display(top5.rename(columns={"score_bert": "prob_pos"}).reset_index(drop=True))

acc_seq = ct_bert["accuracy"].to_numpy()
S["confidence"] = {
    "bert_share_of_errors_conf_ge_0.9": float(ct_bert.iloc[-1]["share_of_errors"]),
    "bert_n_errors_conf_ge_0.9": int(ct_bert.iloc[-1]["n_errors"]),
    "bert_n_errors": int(bert_wrong.sum()),
    "bert_share_of_predictions_conf_ge_0.9": float(ct_bert.iloc[-1]["n"] / len(y)),
    "bert_accuracy_conf_ge_0.9": float(ct_bert.iloc[-1]["accuracy"]),
    "bert_accuracy_by_bin": [float(a) for a in acc_seq],
    "bert_accuracy_monotonic": bool(np.all(np.diff(acc_seq) > 0)),
    "distilbert_share_of_errors_conf_ge_0.9": float(ct_dist.iloc[-1]["share_of_errors"]),
    "distilbert_accuracy_by_bin": [float(a) for a in ct_dist["accuracy"]],
    "distilbert_accuracy_monotonic": bool(np.all(np.diff(ct_dist["accuracy"].to_numpy()) > 0)),
    "top5_conf_min": float(top5.assign(c=np.maximum(top5["score_bert"], 1 - top5["score_bert"]))["c"].min()),
}

# %% [markdown]
# **Answer (6).**

# %%
Q = S["confidence"]
md(f"""
**{100 * Q['bert_share_of_errors_conf_ge_0.9']:.1f}%** of BERT's errors ({Q['bert_n_errors_conf_ge_0.9']:,} of {Q['bert_n_errors']:,}) are made with confidence ≥ 0.9, because
{100 * Q['bert_share_of_predictions_conf_ge_0.9']:.1f}% of all its predictions are that confident (accuracy in that bin {Q['bert_accuracy_conf_ge_0.9']:.4f}). Accuracy by
confidence bin (0.5–0.6, 0.6–0.7, 0.7–0.8, 0.8–0.9, ≥ 0.9): {', '.join(f'{a:.3f}' for a in Q['bert_accuracy_by_bin'])}.
**Accuracy does {'' if Q['bert_accuracy_monotonic'] else 'not '}rise in every bin:** {'it is monotone' if Q['bert_accuracy_monotonic'] else 'it is not monotone (a higher-confidence bin is less accurate than a lower one)'}; the four bins below 0.9 are only
{100 * min(Q['bert_accuracy_by_bin'][:4]):.0f}–{100 * max(Q['bert_accuracy_by_bin'][:4]):.0f}% accurate, close to a coin flip, while the top bin is {100 * Q['bert_accuracy_by_bin'][-1]:.0f}%. The model's confidence
is therefore a useful flag mainly at the low end: the {100 - 100 * Q['bert_share_of_predictions_conf_ge_0.9']:.1f}% of predictions below 0.9 hold
{100 * (1 - Q['bert_share_of_errors_conf_ge_0.9']):.1f}% of the errors, but the majority of errors cannot be caught by a confidence threshold.
DistilBERT shows the same pattern ({100 * Q['distilbert_share_of_errors_conf_ge_0.9']:.1f}% of its errors at ≥ 0.9). The five most confident errors above all
have confidence ≥ {Q['top5_conf_min']:.3f}; they are read in section 8.
""")

# %% [markdown]
# ## 7. Where BERT and SVM disagree
#
# **Question:** how often do the models differ, and what do the disagreements look like?

# %%
ag_svm = ea.agreement_table(preds, "bert", "svm")
ag_dis = ea.agreement_table(preds, "bert", "distilbert")
md("**BERT vs SVM**")
display(ag_svm.round(4))
md("**BERT vs DistilBERT**")
display(ag_dis.round(4))
S["agreement"] = {
    "bert_vs_svm": {r.category: {"n": int(r.n), "share": float(r.share)} for r in ag_svm.itertuples()},
    "bert_vs_distilbert": {r.category: {"n": int(r.n), "share": float(r.share)} for r in ag_dis.itertuples()},
}

# 3 reviews BERT gets right and SVM wrong (SVM most confident = largest |margin|), and 3 the other way
# round (BERT most confident wrong). SVM scores are decision-function margins, BERT's are probabilities.
y_ = preds["label"]
bert_ok, svm_ok = preds["pred_bert"] == y_, preds["pred_svm"] == y_
a = preds[bert_ok & ~svm_ok].assign(c=lambda d: d["score_svm"].abs()).nlargest(3, "c")
b = preds[~bert_ok & svm_ok].assign(c=lambda d: np.maximum(d["score_bert"], 1 - d["score_bert"])).nlargest(3, "c")


def examples(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["review_id", "label", "pred_bert", "score_bert", "pred_svm", "score_svm", "n_tokens"]].copy()
    out["text_clean (first 500 chars)"] = [trunc(text_of[r]) for r in out["review_id"]]
    return out.reset_index(drop=True)


md("**BERT right, SVM wrong** (the 3 where the SVM is most confident, by decision-function margin)")
display(examples(a))
md("**SVM right, BERT wrong** (the 3 where BERT is most confident)")
display(examples(b))

# %% [markdown]
# **Answer (7).**

# %%
A = S["agreement"]["bert_vs_svm"]
D = S["agreement"]["bert_vs_distilbert"]
md(f"""
BERT and the SVM are both right on {100 * A['both right']['share']:.2f}% of reviews and both wrong on {100 * A['both wrong']['share']:.2f}%
({A['both wrong']['n']:,} reviews); only BERT is right on {A['only bert right']['n']:,} ({100 * A['only bert right']['share']:.2f}%), only the SVM on
{A['only svm right']['n']:,} ({100 * A['only svm right']['share']:.2f}%) — a {A['only bert right']['n'] / A['only svm right']['n']:.1f}:1 ratio in BERT's favour. BERT and DistilBERT agree
on {100 * (D['both right']['share'] + D['both wrong']['share']):.2f}% of reviews; only BERT is right on {D['only bert right']['n']} and only DistilBERT on
{D['only distilbert right']['n']}. Because {A['both wrong']['n']:,} reviews defeat both BERT and the SVM, a sizeable share of BERT's {S['comparison']['n_bert_errors']:,}
errors ({100 * A['both wrong']['n'] / S['comparison']['n_bert_errors']:.0f}%) is also missed by a completely different model family.

*Reading of 6 examples only (not a measured result):* in the three BERT-right cases the label is positive but the text is critical or hedged
("a very weak attempt", "say skip it", "cheesy… boring" before it improves); the SVM follows the negative wording and BERT is right, but one of
the three (`test_24001`, `prob_pos` 0.643) is close to a coin flip for BERT and arguably a mislabelled or very mixed review. In the three SVM-right
cases the label is negative, but the reviews contain strong praise-like wording or ironic praise ("I loved this movie!", "you gotta love the effort"):
BERT is ≥ 0.997 sure of "positive", while the SVM's margin is almost zero (−0.03 to −0.14), so it is right only by a hair. Six reviews support no
general claim; they merely echo the sarcasm and mixed-sentiment tags of section 8.
""")

# %% [markdown]
# ## 8. Error analysis (40 tagged BERT errors)
#
# **Question:** what kinds of mistakes does BERT make?
#
# **How the tags were made — please read before using the counts.** The sample is 20 false positives and 20 false
# negatives drawn at random (seed 42) from *all* of BERT's test errors (`error_sample.csv`). Each review was read in full
# (and, when above 256 tokens, also in the text BERT actually saw) and tagged by **one reader (Claude Code)** with one
# primary and up to two secondary tags from a fixed list (`error_tags.csv`). With a single reader, a sample of 40 and
# overlapping categories (many reviews are borderline), the counts show **kinds** of errors, **not their exact rates**; a different
# reader might tag some reviews differently, and `mixed_sentiment` in particular is a broad bucket.

# %%
assert list(tags["review_id"]) == list(error_sample["review_id"])
assert set(tags["primary_tag"]) <= set(ea.ERROR_TAGS)
prim = pd.crosstab(tags["primary_tag"], tags["error_type"]).reindex(list(ea.ERROR_TAGS), fill_value=0)
for c in ("FP", "FN"):
    if c not in prim:
        prim[c] = 0
prim = prim[["FP", "FN"]]
prim["total"] = prim.sum(axis=1)
display(prim.sort_values("total", ascending=False))
sec = (tags["secondary_tags"].str.split(";").explode().replace("", np.nan).dropna().value_counts()
       .reindex(list(ea.ERROR_TAGS), fill_value=0).rename("secondary count"))
display(sec.to_frame())
show(ea.plot_error_categories(tags, FIG / "08_error_categories.png"))

top3 = list(prim["total"].sort_values(ascending=False, kind="stable").index[:3])
S["error_tags"] = {
    "n_sampled": len(tags),
    "primary_counts": {t: int(prim.loc[t, "total"]) for t in ea.ERROR_TAGS},
    "primary_fp": {t: int(prim.loc[t, "FP"]) for t in ea.ERROR_TAGS},
    "primary_fn": {t: int(prim.loc[t, "FN"]) for t in ea.ERROR_TAGS},
    "secondary_counts": {t: int(sec[t]) for t in ea.ERROR_TAGS},
    "top3": top3,
    "n_over_256_in_sample": int((tags["n_tokens"] > 256).sum()),
    "verdict_truncated_share_of_over_256": float((tags["primary_tag"] == "verdict_truncated").sum() / (tags["n_tokens"] > 256).sum()),
    "mean_prob_conf_fp": float(np.maximum(tags[tags.error_type == "FP"]["prob_pos"], 1 - tags[tags.error_type == "FP"]["prob_pos"]).mean()),
    "mean_prob_conf_fn": float(np.maximum(tags[tags.error_type == "FN"]["prob_pos"], 1 - tags[tags.error_type == "FN"]["prob_pos"]).mean()),
}
for t in top3:
    md(f"**Examples — `{t}`** ({prim.loc[t, 'total']} of {len(tags)})")
    ex = tags[tags["primary_tag"] == t].head(2)[["review_id", "error_type", "label", "prob_pos", "n_tokens", "secondary_tags", "note"]].copy()
    ex["text_clean (first 500 chars)"] = [trunc(text_of[r]) for r in ex["review_id"]]
    display(ex.reset_index(drop=True))

# %% [markdown]
# **Qualitative pattern (single reader).** Re-reading 8 errors in full for the "so bad it's good" pattern:

# %%
SO_BAD = {"FP": ["test_02468", "test_11937", "test_06726"],
          "FN": ["test_14465", "test_18147", "test_21931", "test_22114", "test_18530"]}
# reader's judgement after re-reading each review in full: confirmed = the reviewer praises a bad film ironically,
# or enjoys a film while calling it bad
CONFIRMED = ["test_02468", "test_11937", "test_06726", "test_14465", "test_18147", "test_22114"]
NOT_CONFIRMED = {"test_21931": "borderline: the acting is called terrible, but the film is described as an odd 'must-see', not as bad",
                 "test_18530": "a deliberately vile cult film praised in repulsive vocabulary, not a bad film enjoyed ironically"}
RATING_IGNORED = ["test_20768", "test_21699"]  # both: positive label, explicit "7/10"-style rating, BERT says negative
assert set(CONFIRMED) | set(NOT_CONFIRMED) == set(SO_BAD["FP"] + SO_BAD["FN"])
tag_of = tags.set_index("review_id")
spread = tag_of.loc[CONFIRMED, "primary_tag"].value_counts().to_dict()
rating_p = {r: float(tag_of.loc[r, "prob_pos"]) for r in RATING_IGNORED}
S["qualitative_pattern"] = {"n_checked": 8, "n_confirmed": len(CONFIRMED), "confirmed": CONFIRMED,
                            "not_confirmed": NOT_CONFIRMED, "primary_tag_of_confirmed": spread,
                            "n_rating_ignored": len(RATING_IGNORED), "rating_ignored_prob_pos": rating_p}
QP = S["qualitative_pattern"]
md(f"""
**Qualitative pattern (single reader).** I re-read these 8 errors (FP `test_02468`, `test_11937`, `test_06726`; FN `test_14465`,
`test_18147`, `test_21931`, `test_22114`, `test_18530`) and confirm **{QP['n_confirmed']} of 8** as "so bad it's good" cases (the reviewer
either praises a bad film ironically or enjoys a film while calling it bad): {', '.join('`' + r + '`' for r in CONFIRMED)}. Not confirmed:
`test_21931` ({NOT_CONFIRMED['test_21931']}) and `test_18530` ({NOT_CONFIRMED['test_18530']}). The {QP['n_confirmed']} confirmed
cases are spread over the primary tags {', '.join(f'`{t}` ({n})' for t, n in spread.items())}, so the pattern **cuts across the
`sarcasm_irony` and `mixed_sentiment` tags and the tag counts above understate it**. Separately, in 2 errors (`test_20768`, `test_21699`) BERT ignored an explicit
"7/10" rating given by the reviewer (`prob_pos` {rating_p['test_20768']:.3f} and {rating_p['test_21699']:.3f} for a positive label). Eight reviews and one reader:
this describes a pattern, not a rate.
""")

# %% [markdown]
# **Overlap sensitivity.** 123 test reviews also appear in train/val. Removing them:

# %%
ov = overlap.set_index("model")
display(ov[["n_removed", "n_kept", "accuracy_all", "accuracy", "f1_all", "f1"]].rename(
    columns={"accuracy_all": "acc (all 25,000)", "accuracy": "acc (without overlap)", "f1_all": "F1 (all)", "f1": "F1 (without overlap)"}))
S["overlap"] = {"n_removed": int(ov["n_removed"].iloc[0]),
                "max_abs_acc_change": float((ov["accuracy"] - ov["accuracy_all"]).abs().max()),
                "max_abs_f1_change": float((ov["f1"] - ov["f1_all"]).abs().max()),
                "bert_acc_without_overlap": float(ov.loc["bert", "accuracy"]),
                "bert_f1_without_overlap": float(ov.loc["bert", "f1"])}

# %% [markdown]
# **Answer (8).**

# %%
T, O = S["error_tags"], S["overlap"]
pc = T["primary_counts"]
md(f"""
Primary tags in the 40-error sample: {', '.join(f'**{t.replace("_", " ")} {pc[t]}**' for t in sorted(pc, key=lambda x: -pc[x]) if pc[t])}.
`mixed sentiment` is the largest group ({pc['mixed_sentiment']} of 40), followed by `sarcasm irony` ({pc['sarcasm_irony']}) and `comparison to other works`
({pc['comparison_to_other_works']}). `label noise` accounts for {pc['label_noise']} reviews (the text contradicts the label, or the review states a rating
that is inconsistent with it), so part of BERT's error rate is not BERT's fault. `verdict truncated` is only {pc['verdict_truncated']} of 40 ({T['n_over_256_in_sample']} of the
sampled reviews exceed 256 tokens), so truncation explains few errors in this sample even though {S['length']['bert_error_rate_over_256'] * 100:.1f}% of long reviews are
misclassified vs {S['length']['bert_error_rate_le_256'] * 100:.1f}% of short ones. In this sample the false negatives are mostly mixed or "so-bad-it's-good" reviews, the false
positives a more varied set (mixed, sarcasm, comparisons, truncation). These are kinds of errors, **not rates** (one reader, n = 40).

**Overlap:** removing the {O['n_removed']} overlapping test reviews changes accuracy by at most {O['max_abs_acc_change']:.4f} and F1 by at most {O['max_abs_f1_change']:.4f} for any model
(BERT: accuracy {O['bert_acc_without_overlap']:.4f}, F1 {O['bert_f1_without_overlap']:.4f}), so the overlap does not affect any conclusion.
""")

# %% [markdown]
# ## 9. Which words drive BERT's decisions?
#
# **Question:** which words of a review move BERT's output most, and do they make sense?
#
# *Method and limits.* Occlusion deletes one whitespace-separated word at a time and records
# `attribution = prob_pos(full text) − prob_pos(text without that word)`: positive = the word pushes this model
# towards "positive". It shows how much each word changes **this model's output on this input**; it is not a full
# explanation of the model and is unreliable when a word's effect depends on others (e.g. "not … good", where deleting
# one word alone can leave the other still doing the work). The six reviews are the most confident true positive, true
# negative, 2 false positives and 2 false negatives among test reviews of at most 150 words, so they are extreme
# examples, not typical ones; the `prob_pos` of each full text was re-computed and matched the saved test predictions
# (within 0.01) before the attributions were stored.

# %%
attr_items = json.loads((EXPLAIN_RESULTS_DIR / "attributions.json").read_text(encoding="utf-8"))
test_items = [it for it in attr_items if it["source"] == "test"]
saved_p = preds.set_index("review_id")["score_bert"]
assert [it["review_id"] for it in test_items] == ["test_22102", "test_10817", "test_03553", "test_07109", "test_14310", "test_22351"]
assert all(abs(it["prob_pos"] - saved_p[it["review_id"]]) < 0.01 for it in test_items)
show(xp.plot_attributions(attr_items, FIG / "09_word_attributions.png"))

rows, S["attributions"] = [], {"examples": {}}
for it in test_items:
    ws = [(w, sc) for w, sc in it["words_and_scores"]]
    top3 = xp.top_words(ws, 3)
    mx = max(abs(sc) for _, sc in ws)
    S["attributions"]["examples"][it["review_id"]] = {"type": it["example_type"], "label": it["label"], "prob_pos": it["prob_pos"],
                                                      "n_words": len(ws), "top3": [[w, sc] for w, sc in top3], "max_abs_attr": mx}
    rows.append({"example": it["example_type"], "review_id": it["review_id"], "label": it["label"], "prob_pos": round(it["prob_pos"], 4),
                 "words": len(ws), "top 3 words (attribution x 1e-3)": ", ".join(f"{w} ({1000 * sc:+.2f})" for w, sc in top3)})
display(pd.DataFrame(rows))
S["attributions"]["max_abs_attr_any_example"] = max(v["max_abs_attr"] for v in S["attributions"]["examples"].values())
S["attributions"]["max_abs_attr_tp_tn_fp"] = max(v["max_abs_attr"] for v in S["attributions"]["examples"].values() if v["type"] in ("TP", "TN", "FP"))

# %% [markdown]
# **Answer (9).**

# %%
AX = S["attributions"]["examples"]
tw = {r: ", ".join(f"“{w}”" for w, _ in v["top3"]) for r, v in AX.items()}
md(f"""
- **True positive `test_22102` (`prob_pos` {AX['test_22102']['prob_pos']:.3f}):** top words {tw['test_22102']} — praise words pushing towards positive, which makes sense.
- **True negative `test_10817` (`prob_pos` {AX['test_10817']['prob_pos']:.3f}):** top words {tw['test_10817']} — negation and "worst" push towards negative, which makes sense.
- **False positive `test_03553` (`prob_pos` {AX['test_03553']['prob_pos']:.3f}):** top words {tw['test_03553']}. The review is plain praise ("a true classic", "the best ever"), so BERT reads it correctly and the
  negative label looks wrong (**label noise**, one of the 4B categories; not one of the 40 tagged reviews).
- **False positive `test_07109` (`prob_pos` {AX['test_07109']['prob_pos']:.3f}):** top words {tw['test_07109']} — literal praise words ("greatest … ever"); the closing line ("I have the brain capacity of an earth worm") shows the praise is ironic, so this
  matches **sarcasm_irony**: BERT follows the surface vocabulary.
- **False negative `test_14310` (`prob_pos` {AX['test_14310']['prob_pos']:.3f}):** top words {tw['test_14310']} — "no plot at all" is read as criticism; the review is mostly a neutral plot description with a positive label, which fits **negation / mixed sentiment**
  (and a doubtful label).
- **False negative `test_22351` (`prob_pos` {AX['test_22351']['prob_pos']:.3f}):** top words {tw['test_22351']} — the review is full of "so bad", "terrible" and ends with "flee as though your very life depended on it", with a
  tongue-in-cheek recommendation for people who "enjoy getting mad at movies"; BERT's reading is understandable and the positive label is doubtful (**label noise** / "so bad it's good").

For all six examples the top words are sentiment-bearing words that a human would also point to, so the attributions look sensible — and the errors are errors of **interpretation** (irony, label noise), not of attention to odd words. A strong
caveat: all six predictions are extremely confident (`prob_pos` ≤ 0.003 or ≥ 0.998), so deleting any single word changes `prob_pos` by at most {S['attributions']['max_abs_attr_any_example']:.4f} (and by at most
{S['attributions']['max_abs_attr_tp_tn_fp']:.4f} in the four examples other than the false negatives); the *ranking* of words is informative, the *size* of each effect is tiny because the output is saturated and several words support the same decision.
""")

# %% [markdown]
# ## 10. Robustness checks
#
# **Question:** do the models handle negation, sarcasm and reviews from other domains? These are 28 sentences written by hand
# (8 negation pairs, 4 sarcastic negatives, 8 product/restaurant sentences), so the results are **illustrations, not measured rates**.
# Transformers received `clean_light(text)`, the SVM the raw sentence.

# %%
rob = pd.read_csv(EXPLAIN_RESULTS_DIR / "robustness_predictions.csv", encoding="utf-8")
rsum = pd.read_csv(EXPLAIN_RESULTS_DIR / "robustness_summary.csv", encoding="utf-8")
assert len(rob) == 28 and rob["set"].value_counts().to_dict() == {"negation": 16, "out_of_domain": 8, "sarcasm": 4}
RK = ["bert", "distilbert", "svm"]
rsum["cell"] = rsum["n_correct"].astype(str) + "/" + rsum["n"].astype(str)
rtab = rsum.pivot(index=["set", "metric"], columns="model", values="cell")[RK].rename(columns=NAME)
display(rtab)

neg = rob[rob["set"] == "negation"]
rows = []
for pid, g in neg.groupby("pair_id"):
    o, f = g[g["item_id"].str.endswith("orig")].iloc[0], g[g["item_id"].str.endswith("flip")].iloc[0]
    row = {"pair": int(pid), "original (label)": f"{o['text']} ({o['label']})", "flipped (label)": f"{f['text']} ({f['label']})"}
    for k in RK:
        both = o[f"pred_{k}"] == o["label"] and f[f"pred_{k}"] == f["label"]
        row[f"{NAME[k]}: score orig → flip"] = f"{o[f'score_{k}']:.3f} → {f[f'score_{k}']:.3f}"
        row[f"{NAME[k]} flips correctly"] = "yes" if both else "NO"
    rows.append(row)
display(pd.DataFrame(rows).set_index("pair"))
show(xp.plot_negation_pairs(rob, FIG / "10_negation_pairs.png"))

rb = rob.set_index("item_id")
R10 = {"accuracy": {k: {s: [int(r.n_correct), int(r.n)] for r in rsum[(rsum.model == k) & (rsum.metric == "accuracy")].itertuples() for s in [r.set]} for k in RK},
       "pairs_flipped_correctly": {k: int(rsum[(rsum.model == k) & (rsum.metric == "pairs_flipped_correctly")]["n_correct"].iloc[0]) for k in RK},
       "n_pairs": 8,
       "ood_by_domain": {k: {d: int((rob[rob["item_id"].str.startswith(f"ood_{d}")][f"pred_{k}"] == rob[rob["item_id"].str.startswith(f"ood_{d}")]["label"]).sum())
                             for d in ("product", "restaurant")} for k in RK},
       "bert_wrong_negation_items": [i for i in neg["item_id"] if rb.loc[i, "pred_bert"] != rb.loc[i, "label"]],
       "bert_wrong_ood_items": [i for i in rob[rob["set"] == "out_of_domain"]["item_id"] if rb.loc[i, "pred_bert"] != rb.loc[i, "label"]],
       "sarcasm_bert_min_prob_pos": float(rob[rob["set"] == "sarcasm"]["score_bert"].min()),
       "svm_correct_sarcasm_items": [i for i in rob[rob["set"] == "sarcasm"]["item_id"] if rb.loc[i, "pred_svm"] == rb.loc[i, "label"]]}
S["robustness"] = R10

# %% [markdown]
# **Answer (10).**

# %%
A10, F10, D10 = R10["accuracy"], R10["pairs_flipped_correctly"], R10["ood_by_domain"]
md(f"""
**Negation.** Pairs where the model gets *both* sentences right: **BERT {F10['bert']}/8, DistilBERT {F10['distilbert']}/8, SVM {F10['svm']}/8** (sentence accuracy
{A10['bert']['negation'][0]}/16, {A10['distilbert']['negation'][0]}/16 and {A10['svm']['negation'][0]}/16). BERT handles negation best; its only miss is `{R10['bert_wrong_negation_items'][0]}`
("I did not hate a single minute of it", `prob_pos` {rb.loc[R10['bert_wrong_negation_items'][0], 'score_bert']:.2f}, double-negative phrasing). The SVM keeps the sign of the positive words ("I did not love the acting" → positive) because a bag of
words cannot see "not" modifying "love"; DistilBERT sits in between. **Sarcasm.** All four sarcastic negatives are classified as **positive by BERT and DistilBERT ({A10['bert']['sarcasm'][0]}/4 correct)**, with BERT's
lowest `prob_pos` at {R10['sarcasm_bert_min_prob_pos']:.3f}; the SVM gets {A10['svm']['sarcasm'][0]}/4 ({', '.join(R10['svm_correct_sarcasm_items'])}, with a decision margin of only
{rb.loc[R10['svm_correct_sarcasm_items'][0], 'score_svm']:.3f}, i.e. a coin flip). No model understands sarcasm here; the transformers are *confidently* wrong. **Other domains.** On 8 product and restaurant sentences BERT and DistilBERT
are right on {A10['bert']['out_of_domain'][0]}/8 (product {D10['bert']['product']}/4, restaurant {D10['bert']['restaurant']}/4; the miss is `{R10['bert_wrong_ood_items'][0]}`, "The blender is loud and leaks everywhere. I returned it.", `prob_pos` {rb.loc[R10['bert_wrong_ood_items'][0], 'score_bert']:.2f}) and
the SVM on {A10['svm']['out_of_domain'][0]}/8. So the movie-trained models transfer well to these short, clearly worded sentences — but with 8 sentences one miss is 12.5 points, so this shows transfer is *possible*, not how well it works, and the SVM's perfect score does not make it better.
""")

# %% [markdown]
# ## 11. Findings & implications

# %%
Cm, T, Q = S["comparison"], S["error_tags"], S["confidence"]
QP, AT, RB = S["qualitative_pattern"], S["attributions"], S["robustness"]
G3 = S["length"]["phase3_val_bert_minus_svm_points"]
findings = f"""## Findings

- **BERT is the best model and clears both success criteria (section 2).** Test accuracy {S['test']['bert']['accuracy']:.4f} [{S['test']['bert']['accuracy_ci_low']:.4f}, {S['test']['bert']['accuracy_ci_high']:.4f}] and F1 {S['test']['bert']['f1']:.4f} [{S['test']['bert']['f1_ci_low']:.4f}, {S['test']['bert']['f1_ci_high']:.4f}] vs {S['test']['svm']['f1']:.4f} F1 for the best baseline (TF-IDF + Linear SVM), a margin of {Cm['f1_margin_over_best_baseline']:.4f} F1; DistilBERT reaches F1 {S['test']['distilbert']['f1']:.4f}. Targets: Logistic Regression accuracy {S['test']['lr']['accuracy']:.4f} (about 0.88–0.90) and BERT accuracy ≥ 0.93 are both met.
- **The differences are statistically solid and validation predicted the ranking (section 3).** All four exact McNemar tests of BERT against the other models are significant after Holm adjustment (largest p = {S['significance']['holm_p_max_str']}); BERT − SVM F1 = {S['significance']['boot_bert_minus_svm']['diff']:+.4f} [{S['significance']['boot_bert_minus_svm']['ci_low']:.4f}, {S['significance']['boot_bert_minus_svm']['ci_high']:.4f}] in a paired bootstrap. From validation to test F1 rose for BERT ({S['val_vs_test']['bert']['delta_f1']:+.4f}) and DistilBERT ({S['val_vs_test']['distilbert']['delta_f1']:+.4f}) and fell for NB ({S['val_vs_test']['nb']['delta_f1']:+.4f}), LR ({S['val_vs_test']['lr']['delta_f1']:+.4f}) and SVM ({S['val_vs_test']['svm']['delta_f1']:+.4f}), so Phase 3's worry that BERT's validation score was optimistic is not borne out.
- **Accuracy costs CPU time with sharply diminishing returns (section 4).** Per 1,000 reviews on CPU: SVM {e.loc['svm', 'cpu_ms_per_1k']:,.0f} ms, DistilBERT {e.loc['distilbert', 'cpu_ms_per_1k']:,.0f} ms, BERT {e.loc['bert', 'cpu_ms_per_1k']:,.0f} ms. SVM → DistilBERT gives {S['cost']['svm_to_distilbert']['f1_points_per_extra_cpu_second_per_1k']:.3f} F1 points per extra second, DistilBERT → BERT only {S['cost']['distilbert_to_bert']['f1_points_per_extra_cpu_second_per_1k']:.3f}.
- **BERT's edge shrinks on the longest reviews but does not vanish (section 5).** BERT − SVM accuracy: {100 * S['length']['bert_minus_svm']['≤128']:+.1f} / {100 * S['length']['bert_minus_svm']['129–256']:+.1f} / {100 * S['length']['bert_minus_svm']['257–512']:+.1f} / {100 * S['length']['bert_minus_svm']['>512']:+.1f} points for ≤128 / 129–256 / 257–512 / >512 tokens; Phase 3's validation estimate of {G3['>512']:+.1f} above 512 tokens was small-sample noise.
- **BERT is confidently wrong most of the time it is wrong (section 6).** {100 * Q['bert_share_of_errors_conf_ge_0.9']:.1f}% of its {Q['bert_n_errors']:,} errors have confidence ≥ 0.9; accuracy rises overall with confidence ({Q['bert_accuracy_by_bin'][0]:.3f} in the lowest bin to {Q['bert_accuracy_by_bin'][-1]:.3f} in the top bin) but not in every bin, so a confidence threshold cannot remove most errors.
- **BERT fixes far more SVM errors than it introduces, but about half its errors are shared (section 7).** BERT alone is right on {S['agreement']['bert_vs_svm']['only bert right']['n']:,} reviews, the SVM alone on {S['agreement']['bert_vs_svm']['only svm right']['n']:,}, while {S['agreement']['bert_vs_svm']['both wrong']['n']:,} reviews ({100 * S['agreement']['bert_vs_svm']['both wrong']['n'] / S['comparison']['n_bert_errors']:.0f}% of BERT's errors) defeat both; removing the {S['overlap']['n_removed']} train/val-overlap test reviews changes no model's accuracy by more than {S['overlap']['max_abs_acc_change']:.4f}.
- **Error kinds (section 8; 40 random BERT errors, one reader, not rates):** mixed sentiment {T['primary_counts']['mixed_sentiment']}, sarcasm/irony {T['primary_counts']['sarcasm_irony']}, comparison to other works {T['primary_counts']['comparison_to_other_works']}, label noise {T['primary_counts']['label_noise']}, verdict truncated {T['primary_counts']['verdict_truncated']}, plot summary {T['primary_counts']['plot_summary_dominates']}, negation {T['primary_counts']['negation']}, other {T['primary_counts']['other']}; truncation explains few of the sampled errors.
- **A "so bad it's good" pattern runs through the errors (section 8; single reader, 8 reviews re-read).** {QP['n_confirmed']} of 8 re-read errors are cases where the reviewer praises a bad film ironically or enjoys it while calling it bad; they are spread over the sarcasm_irony and mixed_sentiment tags, so the tag counts understate the pattern, and in {QP['n_rating_ignored']} further errors BERT ignored an explicit "7/10" rating.
- **Word attributions are sensible but saturated (section 9).** In 6 extreme examples (most-confident correct and wrong predictions of at most 150 words) the top words are sentiment words a human would also pick, and the errors come from irony and doubtful labels rather than odd words; because every one of these predictions has `prob_pos` ≤ 0.003 or ≥ 0.998, no single-word deletion moves `prob_pos` by more than {AT['max_abs_attr_any_example']:.4f}.
- **Robustness (section 10; 28 hand-written sentences, illustrations not rates).** Negation pairs flipped correctly: BERT {RB['pairs_flipped_correctly']['bert']}/8, DistilBERT {RB['pairs_flipped_correctly']['distilbert']}/8, SVM {RB['pairs_flipped_correctly']['svm']}/8; sarcasm (4 negative sentences): BERT {RB['accuracy']['bert']['sarcasm'][0]}/4, DistilBERT {RB['accuracy']['distilbert']['sarcasm'][0]}/4, SVM {RB['accuracy']['svm']['sarcasm'][0]}/4; product/restaurant sentences: BERT {RB['accuracy']['bert']['out_of_domain'][0]}/8, DistilBERT {RB['accuracy']['distilbert']['out_of_domain'][0]}/8, SVM {RB['accuracy']['svm']['out_of_domain'][0]}/8.

### For Phase 5

- **Model choice (yours to decide).** BERT: test F1 {S['test']['bert']['f1']:.4f}, about {S['cost']['cpu_ms_per_review']['bert']:.0f} ms per review on this CPU (i7-12700). DistilBERT: F1 {S['test']['distilbert']['f1']:.4f}, about {S['cost']['cpu_ms_per_review']['distilbert']:.0f} ms. SVM: F1 {S['test']['svm']['f1']:.4f}, about {S['cost']['cpu_ms_per_review']['svm']:.2f} ms. Timings on a weaker demo laptop were not measured and will be slower.
- **Code ready for the app.** `src/inference.py` (`load_transformer`, `predict_transformer`, `load_baseline`, `predict_baseline`) and `src/explain.py` (`occlusion_attributions`, `top_words`; at most 300 words per text; one forward pass per word, so keep explained inputs short; CPU speed of the explanation was not measured) work on CPU (fp32) or GPU (fp16) and do not touch the test split.
- **Example inputs for the demo.** (1) "I did not love the acting." — BERT `prob_pos` {rb.loc['neg_2_flip', 'score_bert']:.3f} (negative, correct), while the SVM says positive (margin {rb.loc['neg_2_flip', 'score_svm']:+.3f}). (2) "The story was neither boring nor predictable." — BERT {rb.loc['neg_8_flip', 'score_bert']:.3f} (positive, correct), DistilBERT {rb.loc['neg_8_flip', 'score_distilbert']:.3f} (wrong). (3) **Known failure:** "Oh great, another two hours of my life I will never get back. Truly a masterpiece." — truly negative, but BERT says `prob_pos` {rb.loc['sarcasm_1', 'score_bert']:.3f}.
"""
md(findings)
(R / "evaluation_findings.md").write_text(findings, encoding="utf-8")
save_json(S, R / "evaluation_summary.json")
print("wrote", R / "evaluation_findings.md", "and", R / "evaluation_summary.json")

# %% [markdown]
# **Answer (11).** The findings above (every number from `S`, the saved summary, or the `results/` CSVs) are written to
# `results/test/evaluation_findings.md` and `results/test/evaluation_summary.json`. The notebook only read saved files in
# this phase: no model was loaded and no new prediction was made here.
