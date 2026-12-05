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
# # Phase 3B — BERT fine-tuning: analysis & findings
#
# All logic lives in `src/` (`src/bert_analysis.py`, `src/evaluate.py`); this notebook only calls it.
# **Nothing is trained and no model is loaded** — it reads the artefacts written by
# `python -m src.experiments run` (Phase 3A). Only the **train** and **val** splits are loaded; the
# test split is never read in Phase 3. Every number in the "Answer" cells and in the findings is
# computed here and saved to `results/bert/bert_summary.json`.

# %% [markdown]
# ## 0. Setup
#
# **Question:** are all Phase 3A artefacts present, and do the saved predictions line up with the
# validation split?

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

from src import bert_analysis as ba
from src import evaluate as ev
from src.bert_data import truncate_ids
from src.config import (
    BASELINES_RESULTS_DIR,
    BERT_RESULTS_DIR,
    BERT_RUNS_DIR,
    FIGURES_DIR,
    MAX_LEN,
    SEED,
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

FIG = FIGURES_DIR / "bert"
FIG.mkdir(parents=True, exist_ok=True)


def md(text: str) -> None:
    """Render a markdown string."""
    display(Markdown(text))


def show(path: Path) -> None:
    """Display a saved figure."""
    display(Image(filename=str(path)))


def pf(p: float) -> str:
    """Format a p-value (never rounds a tiny one to 0)."""
    return "< 0.0001" if p < 1e-4 else f"= {p:.3f}"


def pp(x: float) -> str:
    """Format a difference of two proportions as percentage points."""
    return f"{100 * x:+.2f}"


# Stop (do NOT train) if the selection file or any run it names is missing.
sel_path = BERT_RESULTS_DIR / "selection.json"
if not sel_path.exists():
    raise FileNotFoundError("results/bert/selection.json is missing; run Phase 3A first")
selection = json.loads(sel_path.read_text(encoding="utf-8"))
BEST = selection["best_bert"]["run_id"]
DISTIL = selection["distilbert"]["run_id"]
HEAD, HEAD_TAIL = (c["run_id"] for c in sorted(selection["candidates"], key=lambda c: c["strategy"]))
LEARNING_CURVE = bool(selection["learning_curve_run"])
CURVE_IDS = {1000: f"{BEST}_n1000", 5000: f"{BEST}_n5000"}
needed = {BEST, DISTIL, HEAD, HEAD_TAIL} | (set(CURVE_IDS.values()) if LEARNING_CURVE else set())
missing = [r for r in needed if not (BERT_RUNS_DIR / r / "metrics_val.json").exists()]
if missing or not selection["distilbert"].get("done"):
    raise FileNotFoundError(f"runs named in selection.json are not finished: {missing}")

splits = load_splits(("train", "val"))  # the test split is never loaded in Phase 3
train, val = splits["train"], splits["val"]
runs = ba.load_runs()
runs = runs[runs["run_id"].isin(needed)].reset_index(drop=True)
R = runs.set_index("run_id")

# Prediction alignment: join on review_id, check labels, recompute metrics from the parquet.
P = {rid: ba.load_predictions(rid, val) for rid in needed}
checks = {rid: ba.verify_run(rid, val) for rid in sorted(needed)}
y = val["label"].to_numpy()
assert all((P[r]["review_id"].to_numpy() == val["review_id"].to_numpy()).all() for r in P)
assert all((P[r]["n_tokens"].to_numpy() == P[BEST]["n_tokens"].to_numpy()).all() for r in P)
tokens = P[BEST]["n_tokens"].to_numpy()

results = ba.build_results_table(runs)
results.to_csv(BERT_RESULTS_DIR / "bert_results.csv", index=False, encoding="utf-8")
summary: dict = {"n_train": len(train), "n_val": len(val)}
print(f"train={train.shape}, val={val.shape}; alignment + metric recomputation OK for {len(checks)} runs")
display(results)

# %%
md(
    f"**Answer.** Selection file and all {len(needed)} runs are present. Every run's validation "
    f"predictions match the {len(val):,} validation ids and labels, and accuracy/F1 recomputed from "
    f"the parquet equal `metrics_val.json`. The final BERT is `{BEST}`."
)

# %% [markdown]
# ## 1. Method recap
#
# **Question:** exactly what was fine-tuned, on what text, and with which settings?

# %%
cfg = json.loads((BERT_RUNS_DIR / BEST / "config.json").read_text(encoding="utf-8"))
td = cfg["train_defaults"]
total_gpu_s = float(runs["train_time_s"].sum())
n_ids_max = int(tokens.max())
ex_idx = int(np.argmax(tokens))
ex = {"review_id": val["review_id"].iloc[ex_idx], "n_tokens": n_ids_max}
for strat in ("head", "head_tail"):
    kept = truncate_ids(list(range(n_ids_max - 2)), MAX_LEN, strat)  # ids only, no special tokens
    start = next((i for i in range(1, len(kept)) if kept[i] != kept[i - 1] + 1), len(kept))
    ex[strat] = {"kept_start": start, "kept_end": len(kept) - start, "dropped": n_ids_max - 2 - len(kept)}
summary["method"] = {
    "max_len": MAX_LEN, "lr": td["lr"], "epochs": td["epochs"], "batch": td["per_device_train"],
    "total_gpu_train_s": total_gpu_s, "pct_val_truncated": float(R.loc[BEST, "pct_val_truncated"]),
    "longest_val_review": ex,
}
md(
    f"""**Model and text.** `bert-base-uncased` (and `distilbert-base-uncased`) with a 2-class head, fine-tuned on
`text_clean` (HTML breaks and whitespace normalised only; casing and punctuation untouched, uncased
WordPiece does its own lower-casing). Trained on {len(train):,} reviews, evaluated on {len(val):,}
validation reviews. `max_len` = {MAX_LEN} = 254 text tokens + `[CLS]`/`[SEP]`; {R.loc[BEST, "pct_val_truncated"]:.1f}% of
validation reviews are longer and get truncated.

**Two truncation strategies.** `head` keeps the first 254 tokens; `head_tail` keeps the first 64 and the last 190.
*Worked example* — the longest validation review (`{ex["review_id"]}`) has {n_ids_max:,} tokens including `[CLS]`/`[SEP]`
({n_ids_max - 2:,} text tokens): `head` keeps {ex["head"]["kept_start"]} from the start and {ex["head"]["kept_end"]} from the end
(drops {ex["head"]["dropped"]:,}); `head_tail` keeps {ex["head_tail"]["kept_start"]} from the start and {ex["head_tail"]["kept_end"]} from the
end (drops {ex["head_tail"]["dropped"]:,}).

**Hyperparameters** (`config.json`): lr {td["lr"]:g}, {td["epochs"]} epochs, batch {td["per_device_train"]}, fp16, {td["warmup_fraction"]:.0%} linear warmup,
weight decay {td["weight_decay"]}, evaluation + checkpoint every 1/{td["evals_per_epoch"]} epoch ({cfg["schedule"]["eval_steps"]} steps), early stopping
patience {td["early_stopping_patience"]}, best checkpoint by validation F1, seed {cfg["seed"]}. transformers {cfg["versions"]["transformers"]}, torch {cfg["versions"]["torch"]}.

**Selection rule** (`selection.json`): {selection["rule"]}

**Hardware and budget.** {cfg["gpu"]}; total GPU training time over all {len(runs)} runs: {total_gpu_s / 60:.1f} min
(budget: 2 h). To stay inside that budget we did **not** try `max_len` 512, tail-only truncation, a learning-rate
sweep or extra seeds; every comparison below is therefore a single run per configuration."""
)

# %%
md(
    f"**Answer.** One recipe for all runs (lr {td['lr']:g}, {td['epochs']} epochs, max_len {MAX_LEN}); only the "
    f"truncation strategy and the model differ. The whole phase used {total_gpu_s / 60:.1f} GPU minutes."
)

# %% [markdown]
# ## 2. Training curves of the final BERT run
#
# **Question:** which checkpoint was best, and is there any sign of overfitting?

# %%
curves = ba.load_curves(BEST)
best_epoch = float(R.loc[BEST, "best_epoch"])
path = ba.plot_training_curves(curves, best_epoch, FIG / "01_training_curves.png")
show(path)
va = curves.dropna(subset=["val_loss"]).reset_index(drop=True)
tr = curves.dropna(subset=["train_loss"]).reset_index(drop=True)
i_min_loss = int(va["val_loss"].idxmin())
i_max_f1 = int(va["val_f1"].idxmax())
last_tr = float(tr["train_loss"].iloc[-5:].mean())
summary["curves"] = {
    "best_epoch": best_epoch, "best_val_f1": float(va["val_f1"].max()),
    "epoch_min_val_loss": float(va.loc[i_min_loss, "epoch"]), "min_val_loss": float(va["val_loss"].min()),
    "final_val_loss": float(va["val_loss"].iloc[-1]), "val_loss_epoch1": float(va.loc[va["epoch"].sub(1).abs().idxmin(), "val_loss"]),
    "mean_train_loss_last5_logs": last_tr, "val_f1_epoch1": float(va.loc[va["epoch"].sub(1).abs().idxmin(), "val_f1"]),
    "n_evals": len(va), "stopped_early": bool(R.loc[BEST, "stopped_early"]),
}
display(va.round(4))

# %%
c = summary["curves"]
md(
    f"**Answer.** The best checkpoint is epoch {c['best_epoch']:.2f} (step {int(R.loc[BEST, 'best_step'])}, the last evaluation), "
    f"validation F1 {c['best_val_f1']:.4f}; early stopping never triggered. Validation F1 rose from {c['val_f1_epoch1']:.4f} at epoch 1 "
    f"to {c['best_val_f1']:.4f}. Validation *loss* is lowest at epoch {c['epoch_min_val_loss']:.2f} ({c['min_val_loss']:.4f}) and ends at "
    f"{c['final_val_loss']:.4f}, while the train loss (mean of the last 5 logs) is {c['mean_train_loss_last5_logs']:.4f}. "
    f"So validation loss bottoms out and then rises ({c['min_val_loss']:.4f} → {c['final_val_loss']:.4f}, +{c['final_val_loss'] - c['min_val_loss']:.4f}) while "
    f"validation F1 keeps creeping up: a mild sign of over-confidence on training data (loss penalises confident mistakes, F1 does not), "
    f"not of worse decisions. Choosing the checkpoint by F1 therefore gives a slightly higher loss than the loss-optimal one."
)

# %% [markdown]
# ## 3. head vs head_tail
#
# **Question:** does keeping the end of long reviews (instead of only the beginning) help, by how much, and where?

# %%
head_m, ht_m = R.loc[HEAD], R.loc[HEAD_TAIL]
tab3 = pd.DataFrame({
    "strategy": ["head", "head_tail"],
    "val_f1": [head_m["f1"], ht_m["f1"]], "val_accuracy": [head_m["accuracy"], ht_m["accuracy"]],
    "train_time_s": [head_m["train_time_s"], ht_m["train_time_s"]],
})
display(tab3)
mc_ht = ev.mcnemar_exact(y, P[HEAD_TAIL]["pred"], P[HEAD]["pred"])  # b: head_tail right & head wrong
t_trunc = ev.accuracy_by_bucket(
    y, {"head": P[HEAD]["pred"].to_numpy(), "head_tail": P[HEAD_TAIL]["pred"].to_numpy()}, tokens
)
show(ba.plot_strategy_by_bucket(t_trunc, FIG / "02_truncation_by_length.png"))
piv = t_trunc.pivot(index="bucket", columns="model", values="accuracy").loc[ev.bucket_labels()]
piv["n"] = t_trunc.drop_duplicates("bucket").set_index("bucket")["n"]
piv["diff_pp"] = (piv["head_tail"] - piv["head"]) * 100
bucket_tests = {}
for lab, (lo, hi) in zip(ev.bucket_labels(), [(0, 128), (128, 256), (256, 512), (512, 10**9)]):
    m = (tokens > lo) & (tokens <= hi)
    bucket_tests[lab] = ev.mcnemar_exact(y[m], P[HEAD_TAIL]["pred"].to_numpy()[m], P[HEAD]["pred"].to_numpy()[m])
piv["mcnemar_p"] = [bucket_tests[b]["p_value"] for b in piv.index]
display(piv.round(4))
summary["truncation"] = {
    "head_f1": float(head_m["f1"]), "head_tail_f1": float(ht_m["f1"]),
    "head_acc": float(head_m["accuracy"]), "head_tail_acc": float(ht_m["accuracy"]),
    "f1_diff_pp": float((ht_m["f1"] - head_m["f1"]) * 100), "acc_diff_pp": float((ht_m["accuracy"] - head_m["accuracy"]) * 100),
    "mcnemar": mc_ht, "n_head_tail_only_right": mc_ht["b"], "n_head_only_right": mc_ht["c"],
    "buckets": {b: {"n": int(piv.loc[b, "n"]), "head": float(piv.loc[b, "head"]), "head_tail": float(piv.loc[b, "head_tail"]),
                    "diff_pp": float(piv.loc[b, "diff_pp"]), "mcnemar_p": float(piv.loc[b, "mcnemar_p"])} for b in piv.index},
    "n_val_truncated": int((tokens > MAX_LEN).sum()),
    "acc_diff_pp_truncated": float(
        ((P[HEAD_TAIL]["pred"].to_numpy()[tokens > MAX_LEN] == y[tokens > MAX_LEN]).mean()
         - (P[HEAD]["pred"].to_numpy()[tokens > MAX_LEN] == y[tokens > MAX_LEN]).mean()) * 100
    ),
    "acc_diff_pp_not_truncated": float(
        ((P[HEAD_TAIL]["pred"].to_numpy()[tokens <= MAX_LEN] == y[tokens <= MAX_LEN]).mean()
         - (P[HEAD]["pred"].to_numpy()[tokens <= MAX_LEN] == y[tokens <= MAX_LEN]).mean()) * 100
    ),
}

# %%
tr_s = summary["truncation"]
md(
    f"**Answer.** head_tail is ahead overall: F1 {tr_s['head_tail_f1']:.4f} vs {tr_s['head_f1']:.4f} ({tr_s['f1_diff_pp']:+.2f} points), "
    f"accuracy {tr_s['head_tail_acc']:.4f} vs {tr_s['head_acc']:.4f} ({tr_s['acc_diff_pp']:+.2f} points), at a similar training time "
    f"({ht_m['train_time_s']:.0f} s vs {head_m['train_time_s']:.0f} s). But the exact McNemar test is **not significant** at α = 0.05 "
    f"(head_tail right/head wrong on {mc_ht['b']} reviews, the reverse on {mc_ht['c']}; p = {mc_ht['p_value']:.3f}), so with 2,491 validation reviews and a single "
    f"seed we cannot rule out that the gain is noise. The reviews it can affect are the {tr_s['n_val_truncated']} truncated ones "
    f"(> {MAX_LEN} tokens): on them accuracy changes by {tr_s['acc_diff_pp_truncated']:+.2f} points, on the untruncated ones by "
    f"{tr_s['acc_diff_pp_not_truncated']:+.2f} (identical inputs; any difference there is training noise between two runs). "
    f"Per bucket (exploratory, no multiple-test correction): "
    + "; ".join(f"{b} {v['diff_pp']:+.1f} pts (p = {v['mcnemar_p']:.2f})" for b, v in tr_s["buckets"].items()) + "."
)

# %% [markdown]
# ## 4. DistilBERT vs BERT
#
# **Question:** what does the smaller model cost in accuracy and what does it save in time and memory? Both use
# `head_tail`, so only the model differs.

# %%
d_m, b_m = R.loc[DISTIL], R.loc[BEST]
cols = ["f1", "accuracy", "train_time_s", "val_inference_ms_per_1k_gpu", "peak_vram_gb", "model_size_mb"]
tab4 = pd.DataFrame({"BERT-base": b_m[cols], "DistilBERT": d_m[cols]}).T
display(tab4)
mc_d = ev.mcnemar_exact(y, P[BEST]["pred"], P[DISTIL]["pred"])  # b: BERT right & DistilBERT wrong
rows4 = {
    "bert": {"label": "BERT-base", "val_f1": b_m["f1"], "train_time_s": b_m["train_time_s"],
             "val_inference_ms_per_1k_gpu": b_m["val_inference_ms_per_1k_gpu"]},
    "distilbert": {"label": "DistilBERT", "val_f1": d_m["f1"], "train_time_s": d_m["train_time_s"],
                   "val_inference_ms_per_1k_gpu": d_m["val_inference_ms_per_1k_gpu"]},
}
show(ba.plot_bert_vs_distilbert(rows4, FIG / "03_bert_vs_distilbert.png"))


def cut(a: float, b: float) -> float:
    """Percentage reduction going from a to b."""
    return float(100 * (a - b) / a)


summary["distilbert"] = {
    "bert_f1": float(b_m["f1"]), "distil_f1": float(d_m["f1"]), "bert_acc": float(b_m["accuracy"]), "distil_acc": float(d_m["accuracy"]),
    "acc_cost_pp": float((b_m["accuracy"] - d_m["accuracy"]) * 100), "f1_cost_pp": float((b_m["f1"] - d_m["f1"]) * 100),
    "acc_cost_rel_pct": cut(b_m["accuracy"], d_m["accuracy"]),
    "train_time_cut_pct": cut(b_m["train_time_s"], d_m["train_time_s"]),
    "inference_cut_pct": cut(b_m["val_inference_ms_per_1k_gpu"], d_m["val_inference_ms_per_1k_gpu"]),
    "inference_speedup_x": float(b_m["val_inference_ms_per_1k_gpu"] / d_m["val_inference_ms_per_1k_gpu"]),
    "vram_cut_pct": cut(b_m["peak_vram_gb"], d_m["peak_vram_gb"]), "size_cut_pct": cut(b_m["model_size_mb"], d_m["model_size_mb"]),
    "bert_infer_ms": float(b_m["val_inference_ms_per_1k_gpu"]), "distil_infer_ms": float(d_m["val_inference_ms_per_1k_gpu"]),
    "bert_train_s": float(b_m["train_time_s"]), "distil_train_s": float(d_m["train_time_s"]),
    "bert_vram_gb": float(b_m["peak_vram_gb"]), "distil_vram_gb": float(d_m["peak_vram_gb"]),
    "bert_size_mb": float(b_m["model_size_mb"]), "distil_size_mb": float(d_m["model_size_mb"]),
    "mcnemar": mc_d, "head_inference_ms": float(head_m["val_inference_ms_per_1k_gpu"]),
}

# %%
s4 = summary["distilbert"]
md(
    f"**Answer.** DistilBERT loses {s4['acc_cost_pp']:.2f} accuracy points ({s4['acc_cost_rel_pct']:.1f}% relative; F1 {s4['distil_f1']:.4f} vs "
    f"{s4['bert_f1']:.4f}) and in return needs {s4['train_time_cut_pct']:.0f}% less training time ({s4['distil_train_s']:.0f} s vs {s4['bert_train_s']:.0f} s), "
    f"{s4['inference_cut_pct']:.0f}% less GPU inference time ({s4['distil_infer_ms']:.0f} vs {s4['bert_infer_ms']:.0f} ms per 1k reviews, {s4['inference_speedup_x']:.1f}× faster), "
    f"{s4['vram_cut_pct']:.0f}% less peak VRAM and a {s4['size_cut_pct']:.0f}% smaller model file. The McNemar test says BERT's lead is "
    f"{'significant' if mc_d['p_value'] < 0.05 else 'not significant'} at α = 0.05 (BERT right/DistilBERT wrong on {mc_d['b']} reviews, reverse on {mc_d['c']}; p = {mc_d['p_value']:.3f}). "
    f"Caveat: inference time is a single measurement per run; the two BERT runs have identical compute but measured "
    f"{s4['head_inference_ms']:.0f} (head) vs {s4['bert_infer_ms']:.0f} ms (head_tail), so differences of ~20% in this column are within timing noise; "
    f"the ~2× gap to DistilBERT is far beyond it."
)

# %% [markdown]
# ## 5. Learning curve
#
# **Question:** how much training data does BERT need before it beats the best classical baseline?

# %%
base = pd.read_csv(BASELINES_RESULTS_DIR / "baseline_results.csv", encoding="utf-8").set_index("model")
svm_f1 = float(base.loc["svm", "val_f1"])
if not LEARNING_CURVE:
    md("Learning-curve runs were not executed (`learning_curve_run` is false in `selection.json`); section skipped.")
else:
    pts = [(n, float(R.loc[rid, "f1"])) for n, rid in CURVE_IDS.items()] + [(len(train), float(b_m["f1"]))]
    show(ba.plot_learning_curve(pts, svm_f1, FIG / "04_learning_curve.png"))
    lc = pd.DataFrame({"n_train": [p[0] for p in pts], "val_f1": [p[1] for p in pts],
                       "val_accuracy": [float(R.loc[r, "accuracy"]) for r in [*CURVE_IDS.values(), BEST]]})
    lc["f1_minus_svm_pp"] = (lc["val_f1"] - svm_f1) * 100
    display(lc.round(4))
    summary["learning_curve"] = {
        "svm_f1": svm_f1, **{f"bert_f1_n{n}": f for n, f in pts},
        "diff_vs_svm_pp": {str(n): float((f - svm_f1) * 100) for n, f in pts},
        "n_pct_of_train_5000": float(100 * 5000 / len(train)), "n_pct_of_train_1000": float(100 * 1000 / len(train)),
        "gain_1k_to_5k_pp": float((pts[1][1] - pts[0][1]) * 100), "gain_5k_to_full_pp": float((pts[2][1] - pts[1][1]) * 100),
    }

# %%
if LEARNING_CURVE:
    lcs = summary["learning_curve"]
    md(
        f"**Answer.** With 1,000 reviews ({lcs['n_pct_of_train_1000']:.1f}% of train) BERT reaches F1 {lcs['bert_f1_n1000']:.4f}, "
        f"{abs(lcs['diff_vs_svm_pp']['1000']):.2f} points {'above' if lcs['diff_vs_svm_pp']['1000'] > 0 else 'below'} the SVM trained on all "
        f"{len(train):,} reviews ({svm_f1:.4f}). With 5,000 reviews ({lcs['n_pct_of_train_5000']:.1f}% of train) it reaches {lcs['bert_f1_n5000']:.4f}, "
        f"{abs(lcs['diff_vs_svm_pp']['5000']):.2f} points {'above' if lcs['diff_vs_svm_pp']['5000'] > 0 else 'below'} the SVM. "
        f"Going from 5k to the full set adds only {lcs['gain_5k_to_full_pp']:.2f} points. Each point is one run on one random subset (seed 42), "
        f"so small gaps are not statistically tested here."
    )

# %% [markdown]
# ## 6. BERT vs classical baselines (validation)
#
# **Question:** how far does the final BERT beat the best classical model, and on which reviews do they disagree?

# %%
bp = pd.read_parquet(BASELINES_RESULTS_DIR / "val_predictions.parquet")
D = val[["review_id", "text_clean", "label"]].merge(bp.drop(columns=["label"]), on="review_id", how="left", validate="one_to_one")
assert D["pred_svm"].notna().all() and len(D) == len(val)  # joined on review_id, not on position
assert (bp.set_index("review_id").loc[D["review_id"], "label"].to_numpy() == y).all()
D["bert_pred"] = P[BEST]["pred"].to_numpy()
D["bert_prob"] = P[BEST]["prob_pos"].to_numpy()
D["distil_pred"] = P[DISTIL]["pred"].to_numpy()
D["n_tokens"] = tokens

metrics6 = {
    "bert": {m: float(b_m[m]) for m in ("accuracy", "precision", "recall", "f1", "roc_auc")},
    "distilbert": {m: float(d_m[m]) for m in ("accuracy", "precision", "recall", "f1", "roc_auc")},
}
for k in ("svm", "lr", "nb"):
    metrics6[k] = {m: float(base.loc[k, f"val_{m}"]) for m in ("accuracy", "precision", "recall", "f1", "roc_auc")}
tab6 = pd.DataFrame(metrics6).T
tab6.index = [ev._name(k) for k in tab6.index]
display(tab6)
show(ev.plot_metric_comparison(metrics6, FIG / "05_val_comparison.png", y_min=0.85,
                               title="Validation metrics: fine-tuned BERT vs TF-IDF baselines"))

# %%
mc_s = ev.mcnemar_exact(y, D["bert_pred"], D["pred_svm"])  # b: BERT right & SVM wrong
b_ok, s_ok = D["bert_pred"].to_numpy() == y, D["pred_svm"].to_numpy() == y
agree = {"both_right": int((b_ok & s_ok).sum()), "bert_only": int((b_ok & ~s_ok).sum()),
         "svm_only": int((~b_ok & s_ok).sum()), "both_wrong": int((~b_ok & ~s_ok).sum())}
display(pd.DataFrame([[agree["both_right"], agree["bert_only"]], [agree["svm_only"], agree["both_wrong"]]],
                     index=["BERT right", "BERT wrong"], columns=["SVM right", "SVM wrong"]).rename_axis("2x2 agreement"))
assert mc_s["b"] == agree["bert_only"] and mc_s["c"] == agree["svm_only"]
t_len = ev.accuracy_by_bucket(y, {"bert": D["bert_pred"].to_numpy(), "distilbert": D["distil_pred"].to_numpy(),
                                  "svm": D["pred_svm"].to_numpy()}, tokens)
show(ev.plot_accuracy_by_bucket(t_len, FIG / "06_bert_vs_svm_by_length.png",
                                title="Validation accuracy by review length: BERT, DistilBERT, SVM"))
piv6 = t_len.pivot(index="bucket", columns="model", values="accuracy").loc[ev.bucket_labels()]
piv6["n"] = t_len.drop_duplicates("bucket").set_index("bucket")["n"]
piv6["bert_minus_svm_pp"] = (piv6["bert"] - piv6["svm"]) * 100
display(piv6.round(4))
summary["vs_baselines"] = {
    "bert": metrics6["bert"], "distilbert": metrics6["distilbert"], "svm": metrics6["svm"], "lr": metrics6["lr"], "nb": metrics6["nb"],
    "f1_gain_pp": float((metrics6["bert"]["f1"] - metrics6["svm"]["f1"]) * 100),
    "acc_gain_pp": float((metrics6["bert"]["accuracy"] - metrics6["svm"]["accuracy"]) * 100),
    "auc_gain_pp": float((metrics6["bert"]["roc_auc"] - metrics6["svm"]["roc_auc"]) * 100),
    "distil_f1_gain_vs_svm_pp": float((metrics6["distilbert"]["f1"] - metrics6["svm"]["f1"]) * 100),
    "error_rate_bert": float(1 - metrics6["bert"]["accuracy"]), "error_rate_svm": float(1 - metrics6["svm"]["accuracy"]),
    "error_reduction_pct": cut(1 - metrics6["svm"]["accuracy"], 1 - metrics6["bert"]["accuracy"]),
    "mcnemar": mc_s, "agreement": agree,
    "buckets": {b: {"n": int(piv6.loc[b, "n"]), "bert": float(piv6.loc[b, "bert"]), "distilbert": float(piv6.loc[b, "distilbert"]),
                    "svm": float(piv6.loc[b, "svm"]), "bert_minus_svm_pp": float(piv6.loc[b, "bert_minus_svm_pp"])} for b in piv6.index},
}
vb = summary["vs_baselines"]
md(
    f"**Answer.** The final BERT beats the best baseline (TF-IDF + Linear SVM) by {vb['f1_gain_pp']:.2f} F1 points ({vb['bert']['f1']:.4f} vs {vb['svm']['f1']:.4f}), "
    f"{vb['acc_gain_pp']:.2f} accuracy points and {vb['auc_gain_pp']:.2f} ROC-AUC points; its error rate is {100 * vb['error_rate_bert']:.2f}% vs "
    f"{100 * vb['error_rate_svm']:.2f}% ({vb['error_reduction_pct']:.0f}% fewer errors). DistilBERT also beats the SVM (F1 {vb['distilbert']['f1']:.4f}, {vb['distil_f1_gain_vs_svm_pp']:+.2f} points). "
    f"Exact McNemar BERT vs SVM: BERT right/SVM wrong on {mc_s['b']} reviews, the reverse on {mc_s['c']}, p {pf(mc_s['p_value'])} "
    f"(significant at α = 0.05). Both right: {agree['both_right']:,}; both wrong: {agree['both_wrong']}. By length, BERT − SVM accuracy is "
    + "; ".join(f"{b}: {v['bert_minus_svm_pp']:+.1f} pts" for b, v in vb["buckets"].items()) + "."
)

# %%
# Qualitative examples: ranked by the confidence of the model that is right (BERT: P(correct label);
# SVM: signed decision margin toward the correct label).
D["bert_conf_correct"] = np.where(y == 1, D["bert_prob"], 1 - D["bert_prob"])
D["svm_margin_correct"] = np.where(y == 1, D["score_svm"], -D["score_svm"])
bert_wins = D[b_ok & ~s_ok].nlargest(3, "bert_conf_correct")
svm_wins = D[~b_ok & s_ok].nlargest(3, "svm_margin_correct")


def show_examples(df: pd.DataFrame, heading: str) -> None:
    """Print truncated validation reviews with labels, predictions and scores."""
    lines = [f"**{heading}**", ""]
    for _, r in df.iterrows():
        txt = r["text_clean"][:500] + ("…" if len(r["text_clean"]) > 500 else "")
        lines.append(
            f"- `{r['review_id']}` · {r['n_tokens']} tokens · true: **{'pos' if r['label'] else 'neg'}** · "
            f"BERT: {'pos' if r['bert_pred'] else 'neg'} (P(pos) = {r['bert_prob']:.3f}) · "
            f"SVM: {'pos' if r['pred_svm'] else 'neg'} (score = {r['score_svm']:+.2f})\n  > {txt}"
        )
    md("\n".join(lines))


show_examples(bert_wins, "BERT right, SVM wrong (the 3 where BERT is most confident)")
show_examples(svm_wins, "SVM right, BERT wrong (the 3 where the SVM is most confident)")
summary["examples"] = {"bert_right_svm_wrong": bert_wins["review_id"].tolist(), "svm_right_bert_wrong": svm_wins["review_id"].tolist()}

# %% [markdown]
# *Qualitative reading of 6 examples — an illustration, not evidence.* The three reviews BERT gets right and the
# SVM gets wrong are all positive reviews phrased with hedges or negations ("without the cursing", "I can't
# believe some of the comments", "not as attractive as she was"); the SVM scores sit close to 0 (−0.05 to −0.54),
# i.e. it was nearly undecided, while BERT is at P(pos) = 0.998. In the opposite direction **all three** reviews are
# long (619–785 tokens), so BERT saw only about 254 of their tokens (first 64 + last 190); the two negative ones open
# with plot summary or an unusually long set-up, and the SVM, which sees every word, was confident (score ≈ −1.2).
# Whether this long-review pattern holds in general is checked with counts in section 7, not with these examples.

# %% [markdown]
# ## 7. Findings & implications
#
# **Question:** what do the numbers say overall, and what should Phase 4 check?

# %%
# Extra counts used in the findings: where do BERT's errors sit, and where do the SVM-only wins sit?
bucket_idx = np.searchsorted(np.asarray(ev.BUCKET_EDGES), tokens, side="left")
labels_b = ev.bucket_labels()
bert_err = ~b_ok
svm_only_mask = ~b_ok & s_ok
conf_wrong = bert_err & (np.maximum(D["bert_prob"].to_numpy(), 1 - D["bert_prob"].to_numpy()) >= 0.9)
summary["errors"] = {
    "bert_errors": int(bert_err.sum()),
    "bert_errors_by_bucket": {labels_b[i]: int((bert_err & (bucket_idx == i)).sum()) for i in range(4)},
    "bert_error_rate_by_bucket": {labels_b[i]: float(bert_err[bucket_idx == i].mean()) for i in range(4)},
    "svm_only_wins": int(svm_only_mask.sum()),
    "svm_only_wins_over_512": int((svm_only_mask & (tokens > 512)).sum()),
    "svm_only_wins_over_256": int((svm_only_mask & (tokens > MAX_LEN)).sum()),
    "n_flips_untruncated": int(((P[HEAD]["pred"].to_numpy() != P[HEAD_TAIL]["pred"].to_numpy()) & (tokens <= MAX_LEN)).sum()),
    "n_untruncated": int((tokens <= MAX_LEN).sum()),
    "bert_errors_truncated": int((bert_err & (tokens > MAX_LEN)).sum()),
    "bert_error_rate_truncated": float(bert_err[tokens > MAX_LEN].mean()),
    "bert_error_rate_untruncated": float(bert_err[tokens <= MAX_LEN].mean()),
    "pct_val_over_512": float(100 * (tokens > 512).mean()),
    "pct_val_over_256": float(100 * (tokens > MAX_LEN).mean()),
    "bert_confident_errors_ge_0_9": int(conf_wrong.sum()),
    "bert_false_positives": int(((D["bert_pred"] == 1) & (y == 0)).sum()),
    "bert_false_negatives": int(((D["bert_pred"] == 0) & (y == 1)).sum()),
}
summary["selection"] = {"best_bert": BEST, "distilbert": DISTIL, "total_gpu_train_min": total_gpu_s / 60}
save_json(summary, BERT_RESULTS_DIR / "bert_summary.json")
S = json.loads((BERT_RESULTS_DIR / "bert_summary.json").read_text(encoding="utf-8"))  # rounded to 4 decimals
tr_, d_, lc_, vb_, er_, cv_ = S["truncation"], S["distilbert"], S["learning_curve"], S["vs_baselines"], S["errors"], S["curves"]
bk = tr_["buckets"]
share_svm_long = 100 * er_["svm_only_wins_over_256"] / er_["svm_only_wins"]
findings = f"""\
### Findings

- **BERT clearly beats the best classical baseline.** Validation F1 {vb_["bert"]["f1"]:.4f} vs {vb_["svm"]["f1"]:.4f} for TF-IDF + Linear SVM ({vb_["f1_gain_pp"]:+.2f} points; accuracy {vb_["bert"]["accuracy"]:.4f} vs {vb_["svm"]["accuracy"]:.4f}, ROC-AUC {vb_["bert"]["roc_auc"]:.4f} vs {vb_["svm"]["roc_auc"]:.4f}). That is {vb_["error_reduction_pct"]:.0f}% fewer errors ({100 * vb_["error_rate_bert"]:.2f}% vs {100 * vb_["error_rate_svm"]:.2f}%); exact McNemar: BERT alone right on {vb_["mcnemar"]["b"]} reviews, SVM alone on {vb_["mcnemar"]["c"]}, p {pf(vb_["mcnemar"]["p_value"])}.
- **Keeping the end of long reviews helps only where text is cut most.** head_tail vs head: F1 {tr_["head_tail_f1"]:.4f} vs {tr_["head_f1"]:.4f} ({tr_["f1_diff_pp"]:+.2f} points), not significant overall (McNemar p = {tr_["mcnemar"]["p_value"]:.3f}). The difference sits in reviews above 512 tokens ({bk[">512"]["head_tail"]:.4f} vs {bk[">512"]["head"]:.4f} accuracy, {bk[">512"]["diff_pp"]:+.1f} points, n = {bk[">512"]["n"]}, exploratory uncorrected p = {bk[">512"]["mcnemar_p"]:.3f}); in the other buckets it is between {min(bk[b]["diff_pp"] for b in bk if b != ">512"):+.1f} and {max(bk[b]["diff_pp"] for b in bk if b != ">512"):+.1f} points.
- **Run-to-run noise is of the same size as the overall truncation effect.** Reviews up to {S["method"]["max_len"]} tokens get identical inputs under both strategies, yet the two models disagree on {er_["n_flips_untruncated"]} of those {er_["n_untruncated"]:,} reviews, and per-bucket accuracy differs by up to {max(abs(bk[b]["diff_pp"]) for b in bk if b != ">512"):.1f} points (net {tr_["acc_diff_pp_not_truncated"]:+.2f} overall). That is training noise. We have one seed per configuration, so differences below roughly 1 point should not be over-read.
- **DistilBERT keeps most of the accuracy at half the cost.** It loses {d_["acc_cost_pp"]:.2f} accuracy points ({d_["acc_cost_rel_pct"]:.1f}% relative; F1 {d_["distil_f1"]:.4f} vs {d_["bert_f1"]:.4f}; McNemar p = {d_["mcnemar"]["p_value"]:.3f}) but needs {d_["train_time_cut_pct"]:.0f}% less training time, {d_["inference_cut_pct"]:.0f}% less GPU inference time ({d_["inference_speedup_x"]:.1f}× faster), {d_["vram_cut_pct"]:.0f}% less VRAM and a {d_["size_cut_pct"]:.0f}% smaller file, and still beats the SVM by {vb_["distil_f1_gain_vs_svm_pp"]:.2f} F1 points.
- **Few labels are enough to beat the SVM, but not very few.** BERT trained on 1,000 reviews reaches F1 {lc_["bert_f1_n1000"]:.4f} ({lc_["diff_vs_svm_pp"]["1000"]:+.2f} points vs the SVM trained on all {S["n_train"]:,}); on 5,000 reviews ({lc_["n_pct_of_train_5000"]:.0f}% of train) it reaches {lc_["bert_f1_n5000"]:.4f} ({lc_["diff_vs_svm_pp"]["5000"]:+.2f}); the full set adds another {lc_["gain_5k_to_full_pp"]:.2f} points. One run per size.
- **BERT's edge over the SVM shrinks on the longest reviews.** Accuracy difference BERT − SVM by length: {", ".join(f"{b} {v['bert_minus_svm_pp']:+.1f}" for b, v in vb_["buckets"].items())} points. Above 512 tokens BERT ({vb_["buckets"][">512"]["bert"]:.4f}) is level with the SVM ({vb_["buckets"][">512"]["svm"]:.4f}) and DistilBERT ({vb_["buckets"][">512"]["distilbert"]:.4f}) is below it. A plausible reason is that {er_["pct_val_over_256"]:.1f}% of validation reviews exceed 256 tokens and {er_["pct_val_over_512"]:.1f}% exceed 512, so BERT sees only 254 of their tokens while the SVM sees every word (not tested directly). {er_["svm_only_wins_over_256"]} of the {er_["svm_only_wins"]} reviews only the SVM gets right ({share_svm_long:.0f}%) are truncated ones, versus {er_["pct_val_over_256"]:.0f}% of all validation reviews.
- **Mild over-confidence late in training, no harm to F1.** Validation loss is lowest at epoch {cv_["epoch_min_val_loss"]:.2f} ({cv_["min_val_loss"]:.4f}) and ends at {cv_["final_val_loss"]:.4f}, while validation F1 rises from {cv_["val_f1_epoch1"]:.4f} (epoch 1) to {cv_["best_val_f1"]:.4f} (epoch {cv_["best_epoch"]:.1f}, the best checkpoint); early stopping never fired.
- **The whole phase was cheap.** All {len(runs)} runs took {S["selection"]["total_gpu_train_min"]:.1f} GPU minutes against a 120-minute budget, so `max_len` 512, tail-only truncation, an LR sweep and multiple seeds were left out and remain open.

### For Phase 4

- **Final BERT:** `{BEST}` in `models/bert/{BEST}/`. **DistilBERT:** `{DISTIL}` in `models/bert/{DISTIL}/`. Both use `text_clean` input and head_tail truncation at max_len {S["method"]["max_len"]}.
- **Validation scores are slightly optimistic for the final BERT.** It was chosen over the head model, and its best checkpoint was picked, on validation F1 ({vb_["bert"]["f1"]:.4f}); the test set (used once, in Phase 4) gives the fair number. The baselines were tuned on cross-validation only, so their validation scores are not affected in the same way.
- **Error categories to check on the test set:** (1) truncated reviews (> 256 tokens): {er_["bert_errors_truncated"]} of BERT's {er_["bert_errors"]} validation errors, an error rate of {100 * er_["bert_error_rate_truncated"]:.1f}% vs {100 * er_["bert_error_rate_untruncated"]:.1f}% for untruncated ones (by bucket: {", ".join(f"{b} {100 * v:.1f}%" for b, v in er_["bert_error_rate_by_bucket"].items())}); (2) confident errors: {er_["bert_confident_errors_ge_0_9"]} of BERT's {er_["bert_errors"]} errors give ≥ 0.9 probability to the wrong class; read them to see whether label noise, sarcasm or truncation explains them (none of these is established yet); (3) the {vb_["agreement"]["svm_only"]} reviews only the SVM gets right and the {vb_["agreement"]["both_wrong"]} both get wrong; (4) false positives vs false negatives ({er_["bert_false_positives"]} vs {er_["bert_false_negatives"]} on validation).
"""
(BERT_RESULTS_DIR / "bert_findings.md").write_text(findings, encoding="utf-8")
md(findings)

# %%
md(
    f"**Answer.** BERT beats the TF-IDF + SVM baseline by {vb_['f1_gain_pp']:.2f} F1 points on validation (significant, p {pf(vb_['mcnemar']['p_value'])}); "
    f"head_tail's extra {tr_['f1_diff_pp']:.2f} points over head are not significant overall; DistilBERT is {d_['inference_speedup_x']:.1f}× faster for "
    f"{d_['acc_cost_pp']:.2f} accuracy points; the test set (Phase 4) gives the unbiased numbers."
)
