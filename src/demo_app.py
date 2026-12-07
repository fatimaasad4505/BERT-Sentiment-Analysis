"""Phase 5C: pure handler functions for the Gradio demo (the UI file `app/app.py` only wires them up).

All model access goes through `src.demo_registry`. Never touches the test split.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

from src import preprocess_steps as ps
from src.config import (
    DEMO_ALL_KEYS,
    EXPLAIN_RESULTS_DIR,
    MANIFEST_PATH,
    MODEL_DISPLAY_NAMES,
    TEST_DONE_MARKER,
)
from src.demo_model import validate_text
from src.demo_registry import (
    agreement_sentence,
    compare_all,
    confidence_text,
    explain_any,
    load_any,
    predict_any,
)
from src.explain import normalise_for_display, segment_text

log = logging.getLogger("demo_app")

WARMUP_TEXT = "A good film."
# Categorical labels for the normalised word scores (shown through `gr.HighlightedText(color_map=...)`).
HIGHLIGHT_COLOR_MAP = {"strong +": "#1a9850", "+": "#a6d96a", "−": "#fdae61", "strong −": "#d73027"}
LEGEND_MD = (
    "**Word influence:** <span style='background:#1a9850;color:white;padding:0 4px'>green</span> words push the "
    "prediction towards *Positive*, <span style='background:#d73027;color:white;padding:0 4px'>red</span> words "
    "towards *Negative*; darker = stronger. Words without colour made little difference."
)
SVM_NOTE = "A Linear SVM gives a distance from its decision boundary, not a probability."
DISPLAY_TO_KEY = {MODEL_DISPLAY_NAMES[k]: k for k in DEMO_ALL_KEYS}


# ----------------------------------------------------------------------------- loading
def load_models(keys: tuple[str, ...] | list[str], hub_user: str | None = None) -> dict[str, Any]:
    """Load the requested models in `DEMO_ALL_KEYS` order. BERT is required; any other missing model is skipped."""
    wanted = [k for k in DEMO_ALL_KEYS if k in keys]
    models: dict[str, Any] = {}
    for key in wanted:
        t0 = time.perf_counter()
        try:
            m = load_any(key, hub_user)
        except FileNotFoundError as exc:
            if key == "bert":
                raise
            log.warning("Skipping %s: %s", key, exc)
            continue
        predict_any(m, WARMUP_TEXT)  # warm-up, so the first user request is not slow
        models[key] = m
        log.info("Loaded %s in %.1f s", key, time.perf_counter() - t0)
    if "bert" in wanted and "bert" not in models:  # pragma: no cover - load_any raised above
        raise FileNotFoundError("BERT is required")
    return models


def resolve_hub_user(cli_value: str | None, app_dir: Path | str) -> str | None:
    """CLI value, else env DEMO_HF_USER, else `hub_user` in `app_dir/space_settings.json`, else None."""
    if cli_value:
        return cli_value
    env = os.environ.get("DEMO_HF_USER")
    if env:
        return env
    settings = Path(app_dir) / "space_settings.json"
    if settings.exists():
        with open(settings, encoding="utf-8") as f:
            return json.load(f).get("hub_user") or None
    return None


# ----------------------------------------------------------------------------- handlers
def score_to_label(score: float | None) -> str | None:
    """Normalised word score (-1..1) -> category used by `HIGHLIGHT_COLOR_MAP`; None = no highlight."""
    if score is None:
        return None
    if score >= 0.5:
        return "strong +"
    if score >= 0.15:
        return "+"
    if score > -0.15:
        return None
    if score > -0.5:
        return "−"
    return "strong −"


def _get(models: dict[str, Any], display_name: str) -> Any:
    key = DISPLAY_TO_KEY.get(display_name)
    if key is None or key not in models:
        raise gr.Error(f"The model {display_name!r} is not loaded.")
    return models[key]


def _valid(text: str) -> str:
    try:
        return validate_text(text)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def predict_handler(models: dict[str, Any], display_name: str, text: str) -> tuple[dict | str, str, list]:
    m = _get(models, display_name)
    text = _valid(text)
    try:
        r = predict_any(m, text)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    lines = [f"**{r['display_name']}** predicts **{r['label']}**", confidence_text(r)]
    if r["n_tokens"] is not None:
        lines.append(f"{r['n_tokens']} tokens")
    else:
        lines.append(f"{r['n_words']} words")
    if r["truncation_note"]:
        lines.append(r["truncation_note"])
    lines.append(f"Latency: {r['latency_ms']:.0f} ms")
    if r["prob_pos"] is None:
        lines.append(SVM_NOTE)
        shown: dict | str = r["label"].capitalize()
    else:
        shown = {"Positive": r["prob_pos"], "Negative": 1.0 - r["prob_pos"]}
    return shown, "\n\n".join(lines), []


def explain_handler(models: dict[str, Any], display_name: str, text: str) -> tuple[list, str]:
    m = _get(models, display_name)
    text = _valid(text)
    n_words = sum(k == "word" for _, k in segment_text(text))
    limit = int(m.info["explain_max_words"])
    if n_words > limit:
        msg = (f"Explanations are limited to {limit} words for {m.display_name} so they stay fast; "
               f"this review has {n_words} words.")
        if m.info["kind"] == "transformer":
            msg += " Try a shorter review or a TF-IDF model."
        return [], msg
    t0 = time.perf_counter()
    try:
        highlights = [(seg, score_to_label(sc)) for seg, sc in normalise_for_display(explain_any(m, text, limit))]
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    dt = time.perf_counter() - t0
    msg = (f"Explained {n_words} words in {dt:.1f} s. Each word was removed in turn; the colour shows how much "
           "that changed this model's output (strongest word = 1.0). It is a view of this model, not a full "
           "explanation.")
    if m.info["kind"] == "classical":
        msg += " Stop words are removed before this model sees the text, so they score 0."
    return highlights, msg


def compare_handler(models: dict[str, Any], text: str) -> tuple[pd.DataFrame, str]:
    try:
        df = compare_all(models, text)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return df, agreement_sentence(df)


# ----------------------------------------------------------------------------- static text
def _fmt_row(m: Any) -> str:
    t = m.info["test"]
    acc = f"{t['accuracy']:.4f} ({t['accuracy_ci_low']:.4f}-{t['accuracy_ci_high']:.4f})"
    return (f"| {m.display_name} | {acc} | {t['f1']:.4f} | {t['roc_auc']:.4f} | "
            f"{m.info['cpu_ms_per_1k_phase4']:,.0f} | {m.info['model_size_mb']:,.1f} |")


def header_markdown(models: dict[str, Any]) -> str:
    text = ("Type a movie review and compare how five sentiment classifiers read it. All five models were "
            "trained in this project on IMDb reviews: BERT-base and DistilBERT (fine-tuned transformers) and "
            "three TF-IDF models (Naive Bayes, Logistic Regression, Linear SVM).")
    bert = models.get("bert")
    tfidf = [models[k] for k in ("svm", "lr", "nb") if k in models]
    if bert is not None:
        text += f" On the 25,000-review test set BERT reaches {bert.info['test']['accuracy']:.1%} accuracy"
        if tfidf:
            best = max(tfidf, key=lambda m: m.info["test"]["accuracy"])
            text += f"; the best TF-IDF model ({best.display_name}) reaches {best.info['test']['accuracy']:.1%}"
        text += "."
    return text


def _robustness_numbers() -> dict[tuple[str, str], tuple[int, int]]:
    path = EXPLAIN_RESULTS_DIR / "robustness_summary.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, encoding="utf-8")
    return {(r["set"] + ":" + r["metric"], r["model"]): (int(r["n_correct"]), int(r["n"]))
            for _, r in df.iterrows()}


def about_markdown(models: dict[str, Any]) -> str:
    rows = [models[k] for k in DEMO_ALL_KEYS if k in models]
    table = ["| Model | Test accuracy (95% CI) | Test F1 | ROC-AUC | CPU ms per 1k reviews | Size (MB) |",
             "|---|---|---|---|---|---|", *[_fmt_row(m) for m in rows]]
    reads = []
    for m in rows:
        if m.info["kind"] != "transformer":
            continue
        budget = int(m.info["max_len"]) - 2
        if m.info["strategy"] == "head":
            how = f"the first {budget} tokens"
        else:
            head = int(m.info["max_len"]) // 4
            how = f"the first {head} and the last {budget - head} tokens"
        reads.append(f"{m.display_name} reads at most {m.info['max_len']} tokens ({how} of a longer review)")
    long_para = ("**Long reviews.** " + "; ".join(reads) + ". The TF-IDF models read the whole review, so on very "
                 "long reviews they see words the transformers never do.") if reads else ""
    rob = _robustness_numbers()

    def frac(key: str, model: str) -> str:
        v = rob.get((key, model))
        return f"{v[0]}/{v[1]}" if v else "n/a"

    weak = [
        (f"- **Sarcasm:** BERT got {frac('sarcasm:accuracy', 'bert')} sarcastic sentences right in the Phase 4 "
        "robustness check. The words are positive, the meaning is negative."),
        (f"- **Negation in TF-IDF models:** the Linear SVM flipped {frac('negation:pairs_flipped_correctly', 'svm')} "
        f"negation pairs correctly (BERT {frac('negation:pairs_flipped_correctly', 'bert')}), because "
        "they mostly count words, not word order."),
        "- **Mixed reviews** (good acting, bad plot) are the most common BERT error.",
        "- **Very long reviews:** the transformers read only part of them (see above).",
        "- **Non-English text** is not supported: all models were trained on English reviews only.",
    ]
    hl = ("**Word highlights.** \"Explain words\" removes one word at a time and measures how much the model's "
          "output changes (log-odds for BERT, DistilBERT, Logistic Regression and Naive Bayes; the margin for the "
          "SVM). It is a per-input view of one model, not a full explanation: it is unreliable when words work "
          "together (for example \"not ... good\") and saturates for very confident predictions.")
    robustness_note = ("The robustness checks are 28 hand-written sentences: illustrations, not error rates.")
    return "\n\n".join(["### Test-set results (25,000 reviews, scored once)", "\n".join(table), long_para, hl,
                        "### Known weak spots", "\n".join(weak), robustness_note])


# ----------------------------------------------------------------------------- preprocessing walkthrough (5C2)
DEFAULT_REVIEW = (
    "I didn't expect much from this film.<br /><br />The acting WASN'T bad at all, and the ending was "
    "GREAT!!! 9/10 - I'd watch it again."
)
PIPELINE_NAMES = list(ps.PIPELINE_CHOICES)
WALK_COLOR_MAP = ps.STEP_COLOR_MAP
WALK_HINT = "Click **1. Raw review** to start. Each button unlocks the next step."


def pipeline_key(pipeline_name: str) -> str:
    try:
        return ps.PIPELINE_CHOICES[pipeline_name]
    except KeyError as exc:
        raise gr.Error(f"Unknown pipeline {pipeline_name!r}.") from exc


def step_button_labels(pipeline_name: str) -> list[str]:
    return [f"{i}. {t}" for i, t in enumerate(ps.STEP_TITLES[pipeline_key(pipeline_name)], 1)]


def button_flags(pipeline_name: str, unlocked: int) -> list[bool]:
    """`interactive` flag of every step button of the pipeline: step 1..`unlocked` are enabled."""
    n = len(ps.STEP_TITLES[pipeline_key(pipeline_name)])
    return [i < unlocked for i in range(n)]


def legend_markdown(display: list[tuple[str, str | None]]) -> str:
    """Colour legend for the labels that occur in `display` (matches `WALK_COLOR_MAP`)."""
    seen = [lab for lab in ps.STEP_COLOR_MAP if any(lb == lab for _, lb in display)]
    if not seen:
        return ""
    chips = [f"<span style='background:{ps.STEP_COLOR_MAP[lab]};padding:0 6px;border-radius:3px'>{lab}</span> "
             f"{ps.LABEL_HELP[lab]}" for lab in seen]
    return "**Legend:** " + " &nbsp;·&nbsp; ".join(chips)


def _panel(step: ps.Step, number: int, total: int) -> dict[str, Any]:
    return {
        "number": number, "total": total, "key": step.key, "title": step.title, "explanation": step.explanation,
        "summary": step.stats["summary"], "table_note": step.stats.get("table_note"),
        "display": step.display, "legend": legend_markdown(step.display), "table": step.table,
    }


def _steps(models: dict[str, Any], pipeline_name: str, text: str, upto: int | None) -> list[ps.Step]:
    key = pipeline_key(pipeline_name)
    try:
        return ps.make_steps(key, text, models, upto=upto)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    except FileNotFoundError as exc:
        raise gr.Error(str(exc)) from exc


def walkthrough_step(models: dict[str, Any], pipeline_name: str, text: str, k: int,
                     unlocked: int) -> tuple[list[dict], int]:
    """View for step `k` (1-based) and the new number of unlocked steps (k+1 at least, never fewer)."""
    n = len(ps.STEP_TITLES[pipeline_key(pipeline_name)])
    k = int(k)
    if not 1 <= k <= n:
        raise gr.Error(f"Step must be between 1 and {n}.")
    steps = _steps(models, pipeline_name, text, k)
    return [_panel(steps[k - 1], k, n)], min(n, max(int(unlocked), k + 1))


def walkthrough_all(models: dict[str, Any], pipeline_name: str, text: str) -> tuple[list[dict], int]:
    steps = _steps(models, pipeline_name, text, None)
    return [_panel(s, i, len(steps)) for i, s in enumerate(steps, 1)], len(steps)


def walkthrough_reset() -> tuple[list[dict], int]:
    return [], 1


def _table_records(table: pd.DataFrame | None) -> list[dict] | None:
    if table is None:
        return None
    return json.loads(table.to_json(orient="records"))


def _api_payload(pipeline_name: str, panel: dict) -> dict[str, Any]:
    return {"pipeline": pipeline_key(pipeline_name), "step": panel["number"], "of": panel["total"],
            "title": panel["title"], "explanation": panel["explanation"], "summary": panel["summary"],
            "display": [[seg, lab] for seg, lab in panel["display"]], "table": _table_records(panel["table"])}


def preprocess_step_api(models: dict[str, Any], pipeline_name: str, text: str, step: int) -> dict[str, Any]:
    view, _ = walkthrough_step(models, pipeline_name, text, int(step), 1)
    return _api_payload(pipeline_name, view[0])


def preprocess_all_api(models: dict[str, Any], pipeline_name: str, text: str) -> dict[str, Any]:
    view, _ = walkthrough_all(models, pipeline_name, text)
    return {"pipeline": pipeline_key(pipeline_name), "steps": [_api_payload(pipeline_name, p) for p in view]}


def _read_json(path: Path) -> dict | None:
    if not Path(path).exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dataset_prep_markdown(manifest_path: Path = MANIFEST_PATH, done_path: Path = TEST_DONE_MARKER) -> str:
    """How the dataset was prepared, read from the Phase 1 manifest and the Phase 4 marker (nothing typed by hand)."""
    m = _read_json(manifest_path)
    if m is None:
        return "The dataset preparation record (`results/data_split_manifest.json`) is not available here."
    rows, dd = m["rows"], m["dedupe"]
    raw_train = rows["train"] + rows["val"] + dd["train_total_rows_dropped"]
    total = raw_train + rows["test"]
    lines = [
        (f"- The dataset is **{total:,} labelled IMDb reviews** ({m['dataset_name']}): {raw_train:,} for training "
         f"and {rows['test']:,} for testing, half positive and half negative."),
        (f"- **{dd['train_duplicate_rows_dropped']:,} duplicate training reviews** were removed "
         f"({dd['train_conflict_groups']} duplicate groups had conflicting labels)."),
        (f"- A **stratified {m['val_fraction']:.0%} validation split** (same share of positive and negative) was "
         f"set aside from the cleaned training reviews (random seed {m['seed']})."),
        f"- Final sizes: **{rows['train']:,} train / {rows['val']:,} validation / {rows['test']:,} test**.",
    ]
    done = _read_json(done_path)
    if done is not None:
        lines.append(f"- The {rows['test']:,} test reviews were used **only once**, for the final evaluation "
                     f"(Phase 4, {str(done['timestamp_utc'])[:10]}); no model or setting was chosen with them.")
    else:
        lines.append(f"- The {rows['test']:,} test reviews are kept for one final evaluation only.")
    lines.append("- None of this changes the text itself; the cleaning steps below do.")
    return "\n".join(lines)


__all__ = [
    "DEFAULT_REVIEW",
    "DISPLAY_TO_KEY",
    "HIGHLIGHT_COLOR_MAP",
    "LEGEND_MD",
    "PIPELINE_NAMES",
    "WALK_COLOR_MAP",
    "WALK_HINT",
    "about_markdown",
    "button_flags",
    "compare_handler",
    "dataset_prep_markdown",
    "explain_handler",
    "header_markdown",
    "legend_markdown",
    "load_models",
    "pipeline_key",
    "predict_handler",
    "preprocess_all_api",
    "preprocess_step_api",
    "resolve_hub_user",
    "score_to_label",
    "step_button_labels",
    "walkthrough_all",
    "walkthrough_reset",
    "walkthrough_step",
]
