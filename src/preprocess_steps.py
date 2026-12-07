"""Phase 5C2: step-by-step views of the two text pipelines used by the demo models.

Every step is computed from the previous step's `output`, and the chained result is proven equal to the real
pipelines (`clean_light`, `clean_classical`, the fitted TF-IDF vectoriser, `encode_texts`) in
`tests/test_preprocess_steps.py`. The real functions are not changed.

Imports sklearn only through `src.data` / `src.demo_registry` (Phase 5B exception). Never touches the test split.
"""

from __future__ import annotations

import html
import logging
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

import numpy as np
import pandas as pd

from src.bert_data import truncate_ids
from src.config import LABEL_NAMES
from src.data import (
    _BR_RE,
    _NON_ALPHA_RE,
    _WS_RE,
    CONTRACTION_FRAGMENTS,
    NEGATIONS,
    _classical_stop_words,
    clean_light,
)
from src.demo_model import validate_text
from src.demo_registry import predict_any

CLASSICAL = "classical"
BERT = "bert"
PIPELINE_CHOICES = {"TF-IDF models (SVM, LR, NB)": CLASSICAL, "BERT / DistilBERT": BERT}

STEP_TITLES: dict[str, list[str]] = {
    CLASSICAL: [
        "Raw review",
        "Remove HTML",
        "Normalise whitespace",
        "Lowercase",
        "Expand contractions",
        "Remove punctuation and non-letters",
        "Split into words",
        "Remove stop words, keep negations",
        "Drop word fragments",
        "TF-IDF features",
        "What the model does with them",
    ],
    BERT: [
        "Raw review",
        "Light cleaning",
        "WordPiece tokens",
        "Truncation",
        "Special tokens",
        "Token IDs and attention mask",
        "Model output",
    ],
}

# Categorical colours for `gr.HighlightedText(color_map=...)`; one entry per label used by any step.
STEP_COLOR_MAP: dict[str, str] = {
    "removed": "#d73027",
    "kept negation": "#1a9850",
    "added": "#4575b4",
    "dropped (truncation)": "#bdbdbd",
    "kept": "#d9f0d3",
    "word": "#e0ecf4",
    "no feature": "#fdae61",
    "sub-word piece": "#abd9e9",
    "towards positive": "#66c2a5",
    "towards negative": "#fc8d62",
}
LABEL_HELP: dict[str, str] = {
    "removed": "removed in this step",
    "kept negation": "negation word, always kept",
    "added": "added or changed in this step",
    "dropped (truncation)": "cut off: the model never sees it",
    "kept": "kept",
    "word": "one word (token)",
    "no feature": "not in the TF-IDF vocabulary, so it has no feature",
    "sub-word piece": "continuation piece of a split word (##)",
    "towards positive": "pushes the score towards Positive",
    "towards negative": "pushes the score towards Negative",
}

TABLE_ROWS_FEATURES = 15
TABLE_ROWS_POSITIONS = 20
TOP_CONTRIBUTIONS = 5

_TOK_RE = re.compile(r"\s+|\w+|[^\w\s]")


@dataclass
class Step:
    key: str
    title: str
    explanation: str
    display: list[tuple[str, str | None]]
    table: pd.DataFrame | None
    stats: dict[str, Any]
    output: Any


# ----------------------------------------------------------------------------- helpers
def _merge(segs: list[tuple[str, str | None]]) -> list[tuple[str, str | None]]:
    out: list[tuple[str, str | None]] = []
    for s, lab in segs:
        if not s:
            continue
        if out and out[-1][1] == lab:
            out[-1] = (out[-1][0] + s, lab)
        else:
            out.append((s, lab))
    return out


def _diff(prev: str, new: str) -> tuple[list[tuple[str, str | None]], int, int]:
    """Token-level diff: removed pieces of `prev` ('removed') and inserted pieces of `new` ('added')."""
    a, b = _TOK_RE.findall(prev), _TOK_RE.findall(new)
    segs: list[tuple[str, str | None]] = []
    removed = added = 0
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            segs.append(("".join(a[i1:i2]), None))
            continue
        if i2 > i1:
            piece = "".join(a[i1:i2])
            removed += len(piece)
            segs.append((piece, "removed"))
        if j2 > j1:
            piece = "".join(b[j1:j2])
            added += len(piece)
            segs.append((piece, "added"))
    return _merge(segs), removed, added


def _words_display(words: list[str], labels: list[str | None]) -> list[tuple[str, str | None]]:
    out: list[tuple[str, str | None]] = []
    for i, (w, lab) in enumerate(zip(words, labels, strict=True)):
        if i:
            out.append((" ", None))
        out.append((w, lab))
    return out


def _text_stats(text: str) -> dict[str, int]:
    return {"characters": len(text), "words": len(text.split())}


def _step(key: str, pipeline: str, explanation: str, display, table, stats, output) -> Step:
    idx = [k for k, _ in _KEYS[pipeline]].index(key)
    return Step(key, STEP_TITLES[pipeline][idx], explanation, display, table, stats, output)


_KEYS: dict[str, list[tuple[str, str]]] = {
    CLASSICAL: list(zip(
        ["raw", "html", "whitespace", "lowercase", "contractions", "letters", "words", "stopwords", "fragments",
         "tfidf", "model"], STEP_TITLES[CLASSICAL], strict=True)),
    BERT: list(zip(
        ["raw", "clean", "wordpiece", "truncation", "special", "ids", "output"], STEP_TITLES[BERT], strict=True)),
}


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


# ----------------------------------------------------------------------------- TF-IDF pipeline
def classical_steps(text: str, lr_pipeline: Any, *, upto: int | None = None, validate: bool = True) -> list[Step]:
    """The 11 steps from the raw review to the Logistic Regression prediction.

    `lr_pipeline` is the fitted TF-IDF + LR sklearn pipeline (steps `tfidf`, `clf`). `upto` computes only the
    first `upto` steps. `validate=False` skips the `validate_text` length limit (used by the equality tests).
    """
    if validate:
        text = validate_text(text)
    n_steps = len(STEP_TITLES[CLASSICAL]) if upto is None else upto
    steps: list[Step] = []
    P = CLASSICAL

    def done() -> bool:
        return len(steps) >= n_steps

    # 1 raw
    steps.append(_step("raw", P,
        "This is the review exactly as it comes from IMDb: capital letters, punctuation and HTML left-overs "
        "such as `<br />` are all still there. The TF-IDF models cannot use text in this form, so the next steps "
        "clean it.",
        [(text, None)], None, {**_text_stats(text), "summary": f"{_plural(len(text), 'character')}, "
                               f"{_plural(len(text.split()), 'word')}"}, text))
    if done():
        return steps

    # 2 html (the real clean_light first decodes entities, then turns <br /> into a space)
    prev = steps[-1].output
    out = _BR_RE.sub(" ", html.unescape(prev))
    disp, rem, add = _diff(prev, out)
    steps.append(_step("html", P,
        "IMDb reviews contain HTML: `<br />` marks a line break and entities such as `&amp;` stand for characters. "
        "We decode the entities and replace every `<br />` by a space so the tags do not become fake words.",
        disp, None, {**_text_stats(out), "summary": f"{len(prev):,} characters → {len(out):,} characters "
                     f"({rem:,} removed, {add:,} added)"}, out))
    if done():
        return steps

    # 3 whitespace -> equals clean_light(text)
    prev = steps[-1].output
    out = _WS_RE.sub(" ", prev).strip()
    disp, rem, add = _diff(prev, out)
    steps.append(_step("whitespace", P,
        "Runs of spaces, tabs and new lines are collapsed into one space and the ends are trimmed. This is the "
        "output of `clean_light`, the cleaning that BERT also gets.",
        disp, None, {**_text_stats(out), "summary": f"{len(prev):,} characters → {len(out):,} characters "
                     f"({rem:,} removed, {add:,} added)"}, out))
    if done():
        return steps

    # 4 lowercase
    prev = steps[-1].output
    out = prev.lower()
    disp, _, _ = _diff(prev, out)
    changed = sum(1 for x, y in zip(prev, out) if x != y) if len(prev) == len(out) else abs(len(prev) - len(out))
    steps.append(_step("lowercase", P,
        "Every letter becomes lowercase, so 'Great', 'GREAT' and 'great' count as the same word. The TF-IDF "
        "models count words, so they need one spelling per word.",
        disp, None, {**_text_stats(out), "summary": f"{_plural(changed, 'character')} changed to lowercase"}, out))
    if done():
        return steps

    # 5 contractions (curly quotes first, then the same replace chain as clean_classical)
    prev = steps[-1].output
    out = prev.replace("’", "'").replace("‘", "'")
    out = out.replace("won't", "will not").replace("can't", "cannot")
    out = out.replace("shan't", "shall not").replace("n't", " not")
    disp, rem, add = _diff(prev, out)
    steps.append(_step("contractions", P,
        "Contractions such as \"didn't\" or \"wasn't\" are rewritten with the word 'not' (\"won't\" becomes "
        "'will not', \"can't\" becomes 'cannot'). Without this, the negation would be lost when the apostrophe "
        "is removed in the next step.",
        disp, None, {**_text_stats(out), "summary": f"{len(prev):,} characters → {len(out):,} characters "
                     f"({rem:,} removed, {add:,} added)"}, out))
    if done():
        return steps

    # 6 letters only
    prev = steps[-1].output
    out = _NON_ALPHA_RE.sub(" ", prev)
    segs: list[tuple[str, str | None]] = []
    pos = 0
    n_removed = 0
    for m in _NON_ALPHA_RE.finditer(prev):
        segs.append((prev[pos:m.start()], None))
        segs.append((m.group(0), "removed"))
        n_removed += 1
        pos = m.end()
    segs.append((prev[pos:], None))
    steps.append(_step("letters", P,
        "Everything that is not a letter (punctuation, digits, symbols) is replaced by a space. The TF-IDF "
        "models only use plain words, so '!!!' and '9/10' carry no information for them.",
        _merge(segs), None, {**_text_stats(out), "removed_characters": n_removed,
                             "summary": f"{_plural(n_removed, 'character')} (punctuation, digits, symbols) "
                                        "replaced by spaces"}, out))
    if done():
        return steps

    # 7 split into words
    prev = steps[-1].output
    words = prev.split()
    steps.append(_step("words", P,
        "The text is split at the spaces into separate words, one token per word. From here on the models "
        "work with a list of words, not with a string.",
        _words_display(words, ["word"] * len(words)), None,
        {"words": len(words), "summary": f"{_plural(len(words), 'word')}"}, words))
    if done():
        return steps

    # 8 stop words
    prev = steps[-1].output
    stop = _classical_stop_words()
    labels: list[str | None] = []
    for w in prev:
        labels.append("kept negation" if w in NEGATIONS else "removed" if w in stop else "kept")
    kept = [w for w, lab in zip(prev, labels, strict=True) if lab != "removed"]
    n_stop = labels.count("removed")
    n_neg = sum(w in NEGATIONS for w in kept)
    steps.append(_step("stopwords", P,
        "Very common words such as 'the', 'was' or 'it' say little about sentiment, so they are removed. "
        "Negation words ('not', 'no', 'never', ...) are always kept, because 'not good' means the opposite "
        "of 'good'.",
        _words_display(prev, labels), None,
        {"words_before": len(prev), "words_after": len(kept), "stop_words_removed": n_stop,
         "negations_kept": n_neg,
         "summary": f"{len(prev):,} words → {len(kept):,} words ({_plural(n_stop, 'stop word')} removed, "
                    f"{_plural(n_neg, 'negation')} kept)"}, kept))
    if done():
        return steps

    # 9 fragments
    prev = steps[-1].output
    labels = []
    for w in prev:
        if w in NEGATIONS:
            labels.append("kept negation")
        elif len(w) <= 1 or w in CONTRACTION_FRAGMENTS:
            labels.append("removed")
        else:
            labels.append("kept")
    kept = [w for w, lab in zip(prev, labels, strict=True) if lab != "removed"]
    n_frag = labels.count("removed")
    steps.append(_step("fragments", P,
        "Removing apostrophes and symbols leaves small leftovers such as the 's' of \"film's\" or the 've' of "
        "\"I've\". Single letters and the fragments 've', 're' and 'll' are dropped. The result is exactly "
        "`clean_classical(text)`, the text the TF-IDF models receive.",
        _words_display(prev, labels), None,
        {"words_before": len(prev), "words_after": len(kept), "fragments_removed": n_frag,
         "summary": f"{len(prev):,} words → {len(kept):,} words ({_plural(n_frag, 'fragment')} dropped)"}, kept))
    if done():
        return steps

    # 10 TF-IDF features
    words = steps[-1].output
    cleaned = " ".join(words)
    vec = lr_pipeline.named_steps["tfidf"]
    X = vec.transform([cleaned]).tocsr()
    vocab = vec.vocabulary_
    names = vec.get_feature_names_out()
    terms = Counter(vec.build_analyzer()(cleaned))
    order = np.argsort(-X.data, kind="stable")
    rows = [{"Feature": names[X.indices[i]],
             "Kind": "phrase (2 words)" if " " in names[X.indices[i]] else "word",
             "Times in review": terms[names[X.indices[i]]],
             "TF-IDF weight": round(float(X.data[i]), 4)} for i in order[:TABLE_ROWS_FEATURES]]
    table = pd.DataFrame(rows, columns=["Feature", "Kind", "Times in review", "TF-IDF weight"])
    labels = [None if w in vocab else "no feature" for w in words]
    no_feature = list(dict.fromkeys(w for w, lab in zip(words, labels, strict=True) if lab))
    n_bi = int(sum(" " in names[j] for j in X.indices))
    shown = ", ".join(no_feature[:15]) + (" …" if len(no_feature) > 15 else "")
    summary = (f"{X.nnz:,} of {len(vocab):,} features are non-zero ({X.nnz - n_bi:,} words, {n_bi:,} two-word "
               f"phrases); {_plural(len(no_feature), 'word')} without a feature")
    if no_feature:
        summary += f": {shown}"
    steps.append(_step("tfidf", P,
        "The word list becomes one row of numbers. The model has a fixed vocabulary of words and two-word "
        "phrases; each one that occurs in the review gets a TF-IDF weight (frequent in this review but rare "
        f"overall = high). The table shows the {TABLE_ROWS_FEATURES} highest weights. Words that are not in the "
        "vocabulary are ignored.",
        _words_display(words, labels), table,
        {"nonzero_features": int(X.nnz), "vocabulary_size": len(vocab), "phrase_features": n_bi,
         "no_feature_words": no_feature, "table_note": f"top {TABLE_ROWS_FEATURES} of {X.nnz} by weight",
         "summary": summary}, X))
    if done():
        return steps

    # 11 what the model does with them (exact for a linear model)
    X = steps[-1].output
    clf = lr_pipeline.named_steps["clf"]
    coef = np.asarray(clf.coef_[0], dtype=np.float64)
    intercept = float(clf.intercept_[0])
    w = X.data.astype(np.float64)
    contrib = w * coef[X.indices]
    z = float(contrib.sum()) + intercept
    prob = float(1.0 / (1.0 + np.exp(-z)))
    pred = int(clf.predict(X)[0])
    label = LABEL_NAMES[pred]
    by = np.argsort(contrib, kind="stable")
    pos_idx = [i for i in by[::-1][:TOP_CONTRIBUTIONS] if contrib[i] > 0]
    neg_idx = [i for i in by[:TOP_CONTRIBUTIONS] if contrib[i] < 0]
    rows = []

    def add_row(i: int, direction: str) -> None:
        f = names[X.indices[i]]
        rows.append({"Feature": f, "TF-IDF weight": round(float(w[i]), 4),
                     "Coefficient": round(float(coef[X.indices[i]]), 4),
                     "Contribution": round(float(contrib[i]), 4), "Direction": direction})

    for i in pos_idx:
        add_row(i, "towards positive")
    for i in neg_idx:
        add_row(i, "towards negative")
    shown_ids = set(pos_idx) | set(neg_idx)
    rest = float(sum(contrib[i] for i in range(len(contrib)) if i not in shown_ids))
    rows.append({"Feature": f"(all {len(contrib) - len(shown_ids):,} other features)", "TF-IDF weight": None,
                 "Coefficient": None, "Contribution": round(rest, 4), "Direction": ""})
    rows.append({"Feature": "intercept", "TF-IDF weight": None, "Coefficient": None,
                 "Contribution": round(intercept, 4), "Direction": ""})
    rows.append({"Feature": "TOTAL (log-odds)", "TF-IDF weight": None, "Coefficient": None,
                 "Contribution": round(z, 4), "Direction": f"P(positive) = {prob:.4f}"})
    table = pd.DataFrame(rows, columns=["Feature", "TF-IDF weight", "Coefficient", "Contribution", "Direction"])
    table = table.astype(object).where(table.notna(), "")  # blank cells instead of NaN
    words = steps[-2].output
    uni = {names[j]: float(c) for j, c in zip(X.indices, contrib, strict=True) if " " not in names[j]}
    labels = [None if w_ not in uni else "towards positive" if uni[w_] > 0 else "towards negative"
              for w_ in words]
    steps.append(_step("model", P,
        "Logistic Regression multiplies each feature's TF-IDF weight by its learned coefficient and adds the "
        "results and a constant (the intercept). A positive total means Positive. This is the model's exact "
        "calculation, so the contributions below add up to its output. The table shows the five strongest "
        "features in each direction; words are coloured by their one-word feature.",
        _words_display(words, labels), table,
        {"log_odds": z, "prob_pos": prob, "pred": pred, "label": label, "intercept": intercept,
         "contribution_sum": float(contrib.sum()), "table_note": f"top {TOP_CONTRIBUTIONS} per direction",
         "summary": f"sum of contributions {contrib.sum():+.3f} + intercept {intercept:+.3f} = log-odds {z:+.3f} "
                    f"→ P(positive) = {prob:.3f} → {label}"},
        {"prob_pos": prob, "pred": pred, "label": label}))
    return steps


# ----------------------------------------------------------------------------- BERT pipeline
def _tokenize_ids(tokenizer: Any, text: str) -> list[int]:
    """Same call as `encode_texts` (no special tokens, no truncation); the long-text warning is silenced."""
    tok_logger = logging.getLogger("transformers.tokenization_utils_base")
    old = tok_logger.level
    tok_logger.setLevel(logging.ERROR)
    try:
        return list(tokenizer([text], add_special_tokens=False, truncation=False)["input_ids"][0])
    finally:
        tok_logger.setLevel(old)


def bert_steps(
    text: str, tokenizer: Any, model: Any, max_len: int, strategy: str, *, upto: int | None = None,
    validate: bool = True,
) -> list[Step]:
    """The 7 steps from the raw review to BERT's prediction. `model` is a `DemoModel`-like object whose
    prediction is read through `predict_any` (the demo's real prediction path)."""
    if validate:
        text = validate_text(text)
    n_steps = len(STEP_TITLES[BERT]) if upto is None else upto
    steps: list[Step] = []
    P = BERT
    raw_text = text

    def done() -> bool:
        return len(steps) >= n_steps

    steps.append(_step("raw", P,
        "This is the review exactly as it comes from IMDb. BERT is trained on text that looks like normal "
        "writing, so almost nothing is removed from it.",
        [(text, None)], None, {**_text_stats(text), "summary": f"{_plural(len(text), 'character')}, "
                               f"{_plural(len(text.split()), 'word')}"}, text))
    if done():
        return steps

    prev = steps[-1].output
    out = clean_light(prev)
    disp, rem, add = _diff(prev, out)
    steps.append(_step("clean", P,
        "Only HTML line breaks (`<br />`, replaced by a space), HTML entities and extra whitespace are cleaned "
        "(`clean_light`). Stop words, punctuation and capital letters are kept on purpose: words such as 'not' "
        "and marks such as '!' carry sentiment that BERT can read.",
        disp, None, {**_text_stats(out), "summary": f"{len(prev):,} characters → {len(out):,} characters "
                     f"({rem:,} removed, {add:,} added)"}, out))
    if done():
        return steps

    cleaned = steps[-1].output
    ids = _tokenize_ids(tokenizer, cleaned)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    labels = ["sub-word piece" if t.startswith("##") else None for t in tokens]
    n_pieces = labels.count("sub-word piece")
    n_words = len(cleaned.split())
    steps.append(_step("wordpiece", P,
        "BERT's tokenizer is uncased: it lowercases the text and splits it into WordPiece tokens. Common words "
        "stay whole; rare words are split into smaller pieces, and the pieces after the first start with '##'. "
        "Punctuation marks are tokens of their own.",
        _words_display(tokens, labels), None,
        {"words": n_words, "tokens": len(ids), "subword_pieces": n_pieces,
         "summary": f"{n_words:,} words → {len(ids):,} tokens ({n_pieces:,} are ## continuation pieces)"}, ids))
    if done():
        return steps

    ids = steps[-1].output
    tokens = tokenizer.convert_ids_to_tokens(ids)
    budget = max_len - 2
    kept_idx = truncate_ids(list(range(len(ids))), max_len, strategy)
    keep = set(kept_idx)
    labels = ["kept" if i in keep else "dropped (truncation)" for i in range(len(ids))]
    kept_ids = [ids[i] for i in kept_idx]
    n_drop = len(ids) - len(kept_ids)
    if n_drop == 0:
        expl_rule = (f"This review has {len(ids):,} tokens, which fits into the limit of {budget} content tokens "
                     f"(maximum length {max_len} minus [CLS] and [SEP]), so nothing is dropped.")
        summary = f"{len(ids):,} tokens fit into {budget}; nothing dropped"
        head_n = tail_n = None
    else:
        head_n = next((i for i in range(len(kept_idx)) if kept_idx[i] != i), len(kept_idx))
        tail_n = len(kept_idx) - head_n
        expl_rule = (f"BERT reads at most {max_len} tokens, of which {budget} are content. This review has "
                     f"{len(ids):,} tokens, so the model keeps the first {head_n} and the last {tail_n} "
                     f"(strategy {strategy!r}) and the {n_drop:,} tokens in the middle are cut off. The "
                     "beginning and the end of a review usually hold the verdict." if strategy == "head_tail"
                     else f"BERT reads at most {max_len} tokens, of which {budget} are content. This review has "
                          f"{len(ids):,} tokens, so the model keeps the first {head_n} and the rest "
                          f"({n_drop:,} tokens) is cut off.")
        summary = (f"{len(ids):,} tokens → {len(kept_ids):,} kept (first {head_n} + last {tail_n}), "
                   f"{n_drop:,} dropped")
    steps.append(_step("truncation", P, expl_rule, _words_display(tokens, labels), None,
        {"tokens_before": len(ids), "tokens_kept": len(kept_ids), "tokens_dropped": n_drop,
         "head_kept": head_n, "tail_kept": tail_n, "max_len": max_len, "strategy": strategy,
         "summary": summary}, kept_ids))
    if done():
        return steps

    kept_ids = steps[-1].output
    full = [tokenizer.cls_token_id, *kept_ids, tokenizer.sep_token_id]
    tokens = tokenizer.convert_ids_to_tokens(full)
    labels = ["added", *[None] * len(kept_ids), "added"]
    steps.append(_step("special", P,
        "BERT expects every input to start with the special token [CLS] and to end with [SEP]. They are added "
        "here; the [CLS] position is the one the classifier reads to decide Positive or Negative.",
        _words_display(tokens, labels), None,
        {"length": len(full), "summary": f"{len(kept_ids):,} tokens → {len(full):,} tokens "
                                          "([CLS] and [SEP] added)"}, full))
    if done():
        return steps

    full = steps[-1].output
    tokens = tokenizer.convert_ids_to_tokens(full)
    mask = [1] * len(full)
    n_show = min(TABLE_ROWS_POSITIONS, len(full))
    table = pd.DataFrame({"Position": range(n_show), "Token": tokens[:n_show], "ID": full[:n_show],
                          "Attention mask": mask[:n_show]})
    steps.append(_step("ids", P,
        "The model works with numbers: each token is replaced by its ID in BERT's vocabulary. The attention "
        "mask tells the model which positions hold real tokens (1); there is no padding here because the demo "
        f"reads one review at a time. The table shows the first {n_show} of {len(full)} positions.",
        [], table,
        {"length": len(full), "max_len": max_len, "table_note": f"first {n_show} of {len(full)} positions",
         "summary": f"{len(full):,} positions (maximum {max_len}), all with attention mask 1"},
        {"input_ids": full, "attention_mask": mask}))
    if done():
        return steps

    r = predict_any(model, raw_text)
    prob = float(r["prob_pos"])
    label = r["label"]
    table = pd.DataFrame({"": ["P(positive)", "P(negative)", "Prediction"],
                          "Value": [f"{prob:.4f}", f"{1.0 - prob:.4f}", label.capitalize()]})
    steps.append(_step("output", P,
        "The model reads the token IDs and the attention mask and outputs two scores, which are turned into "
        "probabilities. The review is classified as Positive when P(positive) is at least 0.5. This is the same "
        "prediction the other tab shows for this review.",
        [(f"{label.capitalize()}  (P(positive) = {prob:.3f})",
          "towards positive" if r["pred"] == 1 else "towards negative")], table,
        {"prob_pos": prob, "pred": int(r["pred"]), "label": label, "n_tokens": r["n_tokens"],
         "truncation_note": r["truncation_note"],
         "summary": f"P(positive) = {prob:.3f} → {label}"}, {"prob_pos": prob, "pred": int(r["pred"]),
                                                              "label": label}))
    return steps


def make_steps(pipeline: str, text: str, models: dict[str, Any], *, upto: int | None = None) -> list[Step]:
    """Steps for `pipeline` ('classical' or 'bert') using the loaded demo models (`models['lr']`, `models['bert']`)."""
    if pipeline == CLASSICAL:
        if "lr" not in models:
            raise FileNotFoundError("The Logistic Regression model is not loaded.")
        return classical_steps(text, models["lr"].pipeline, upto=upto)
    if pipeline == BERT:
        if "bert" not in models:
            raise FileNotFoundError("The BERT model is not loaded.")
        m = models["bert"]
        return bert_steps(text, m.tokenizer, m, m.max_len, m.strategy, upto=upto)
    raise ValueError(f"Unknown pipeline {pipeline!r}")
