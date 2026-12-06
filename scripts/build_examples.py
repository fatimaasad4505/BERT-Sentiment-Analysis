"""Build app/examples.json: 6 example inputs for the demo, with the build-time predictions of all 5 models.

Validation data and hand-written sentences only; the test split is never loaded.
Run: .venv/Scripts/python.exe scripts/build_examples.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import DEMO_ALL_KEYS, EXPLAIN_RESULTS_DIR, LABEL_NAMES
from src.data import load_splits
from src.demo_registry import load_any, predict_any

BERT_RUN = "p3_bert_L256_head_tail_lr2e-5_s42"
OUT = ROOT / "app" / "examples.json"


def build_entries(models: dict) -> list[dict]:
    rob = pd.read_csv(EXPLAIN_RESULTS_DIR / "robustness_predictions.csv", encoding="utf-8")
    entries: list[dict] = []

    entries.append({
        "id": "positive", "title": "Positive review",
        "text": "An absolute joy from start to finish. The cast is wonderful and the script is sharp and funny.",
        "expected_label": "positive", "expect_correct": True,
        "note": "A clear positive review: every model should agree.", "source": "hand-written",
    })
    entries.append({
        "id": "negative", "title": "Negative review",
        "text": "A dull, lifeless film. The acting is wooden and I nearly walked out halfway through.",
        "expected_label": "negative", "expect_correct": True,
        "note": "A clear negative review: every model should agree.", "source": "hand-written",
    })

    flips = rob[(rob["set"] == "negation") & rob["item_id"].str.endswith("_flip")].sort_values("pair_id")
    others = [k for k in DEMO_ALL_KEYS if k != "bert"]
    best = None  # (n_wrong_others, row); ties -> lowest pair_id (flips is sorted, so strict > keeps the first)
    for _, r in flips.iterrows():
        if predict_any(models["bert"], r["text"])["pred"] != int(r["label"]):
            continue
        n_wrong = sum(predict_any(models[k], r["text"])["pred"] != int(r["label"]) for k in others)
        if best is None or n_wrong > best[0]:
            best = (n_wrong, r)
    if best is None:
        raise SystemExit("BERT gets no flipped negation sentence right. Stop and ask.")
    n_wrong, row = best
    note = "Negation: compare all models"
    note += " - the TF-IDF models struggle here." if n_wrong else "."
    entries.append({
        "id": "negation", "title": "Negation", "text": row["text"],
        "expected_label": LABEL_NAMES[int(row["label"])], "expect_correct": True, "note": note,
        "source": f"results/explain/robustness_predictions.csv:{row['item_id']}",
    })

    sar = rob[rob["set"] == "sarcasm"]
    sar = sar[sar["pred_bert"] != sar["label"]]
    row = sar.loc[sar["score_bert"].sub(0.5).abs().idxmax()]  # most confident wrong prediction
    entries.append({
        "id": "sarcasm_failure", "title": "Sarcasm (known failure)", "text": row["text"],
        "expected_label": LABEL_NAMES[int(row["label"])], "expect_correct": False,
        "note": "Known failure: sarcasm. The words are positive, the meaning is negative.",
        "source": f"results/explain/robustness_predictions.csv:{row['item_id']}",
    })

    ood = rob[rob["item_id"].str.startswith("ood_restaurant")].sort_values("item_id")
    row = ood[ood["pred_bert"] == ood["label"]].iloc[0]
    entries.append({
        "id": "out_of_domain", "title": "Out of domain (restaurant)", "text": row["text"],
        "expected_label": LABEL_NAMES[int(row["label"])], "expect_correct": True,
        "note": "Models were trained on movie reviews only; this is a restaurant review.",
        "source": f"results/explain/robustness_predictions.csv:{row['item_id']}",
    })

    vp = pd.read_parquet(ROOT / "results" / "bert" / "runs" / BERT_RUN / "val_predictions.parquet")
    vp = vp[(vp["n_tokens"] > 512) & (vp["pred"] == vp["label"])].sort_values(["n_tokens", "review_id"])
    r = vp.iloc[0]
    val = load_splits(("train", "val"))["val"].set_index("review_id")
    entries.append({
        "id": "long_review", "title": "Long review", "text": val.loc[r["review_id"], "text"],
        "expected_label": LABEL_NAMES[int(r["label"])], "expect_correct": True,
        "note": "Long review: BERT reads only part of it, while the TF-IDF models read all of it.",
        "source": f"validation:{r['review_id']} ({int(r['n_tokens'])} tokens)",
    })
    return entries


def main() -> None:
    models = {k: load_any(k) for k in DEMO_ALL_KEYS}
    entries = build_entries(models)
    for e in entries:
        e["predictions_at_build"] = {k: predict_any(models[k], e["text"])["label"] for k in DEMO_ALL_KEYS}
        bert = e["predictions_at_build"]["bert"]
        ok = (bert == e["expected_label"]) == e["expect_correct"]
        if not ok:
            raise SystemExit(f"Example {e['id']!r}: BERT predicted {bert}, expected {e['expected_label']} "
                             f"(expect_correct={e['expect_correct']}). Stop and ask.")
    ordered = ["id", "title", "text", "expected_label", "expect_correct", "note", "source", "predictions_at_build"]
    entries = [{k: e[k] for k in ordered} for e in entries]
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)
        f.write("\n")
    grid = pd.DataFrame({e["id"]: e["predictions_at_build"] for e in entries}).T[list(DEMO_ALL_KEYS)]
    grid.insert(0, "expected", [e["expected_label"] for e in entries])
    print(grid.to_string())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
