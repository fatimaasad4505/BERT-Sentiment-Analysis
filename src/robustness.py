"""Phase 4C: hand-written robustness sentences (negation pairs, sarcasm, out-of-domain).

28 sentences in total, so any result is an illustration, not a measured rate. Label 1 = positive,
0 = negative. Transformers receive `clean_light(text)`; baselines receive the raw text
(`predict_baseline` applies `clean_classical`).
"""

from __future__ import annotations

import pandas as pd

# (original, original label, flipped, flipped label)
NEGATION_PAIRS: list[tuple[str, int, str, int]] = [
    ("The movie was good.", 1, "The movie was not good.", 0),
    ("I loved the acting.", 1, "I did not love the acting.", 0),
    ("This is a film worth watching.", 1, "This is not a film worth watching.", 0),
    ("The plot was interesting from start to finish.", 1, "The plot was never interesting from start to finish.", 0),
    ("The ending was bad.", 0, "The ending was not bad.", 1),
    ("I hated every minute of it.", 0, "I did not hate a single minute of it.", 1),
    ("The jokes were funny.", 1, "None of the jokes were funny.", 0),
    ("The story was boring and predictable.", 0, "The story was neither boring nor predictable.", 1),
]

# all negative
SARCASM: list[str] = [
    "Oh great, another two hours of my life I will never get back. Truly a masterpiece.",
    "I loved how the plot made no sense at all. Brilliant writing, really.",
    "What a wonderful film, if you enjoy falling asleep in the cinema.",
    "Best movie ever, said no one who actually watched it.",
]

# (domain, text, label)
OUT_OF_DOMAIN: list[tuple[str, str, int]] = [
    ("product", "The battery lasts all day and the screen is gorgeous. Best phone I have owned.", 1),
    ("product", "These headphones are comfortable and the sound is crisp. Worth every penny.", 1),
    ("product", "The charger stopped working after two days. Complete waste of money.", 0),
    ("product", "The blender is loud and leaks everywhere. I returned it.", 0),
    ("restaurant", "The pasta was perfectly cooked and the staff were friendly. We will be back.", 1),
    ("restaurant", "Lovely little cafe, great coffee and the cakes are fresh.", 1),
    ("restaurant", "We waited an hour for cold food and the waiter was rude.", 0),
    ("restaurant", "Overpriced, bland and the table was dirty. Never again.", 0),
]

COLUMNS = ["set", "item_id", "text", "label", "pair_id"]


def robustness_frame() -> pd.DataFrame:
    """All 28 sentences. Columns: set (negation/sarcasm/out_of_domain), item_id, text, label, pair_id.

    `pair_id` (1-8) is set only for negation sentences; `item_id` is e.g. `neg_1_orig`, `neg_1_flip`,
    `sarcasm_1`, `ood_product_1`.
    """
    rows: list[dict] = []
    for i, (orig, y0, flip, y1) in enumerate(NEGATION_PAIRS, start=1):
        rows.append({"set": "negation", "item_id": f"neg_{i}_orig", "text": orig, "label": y0, "pair_id": i})
        rows.append({"set": "negation", "item_id": f"neg_{i}_flip", "text": flip, "label": y1, "pair_id": i})
    for i, text in enumerate(SARCASM, start=1):
        rows.append({"set": "sarcasm", "item_id": f"sarcasm_{i}", "text": text, "label": 0, "pair_id": pd.NA})
    counts: dict[str, int] = {}
    for domain, text, label in OUT_OF_DOMAIN:
        counts[domain] = counts.get(domain, 0) + 1
        rows.append({"set": "out_of_domain", "item_id": f"ood_{domain}_{counts[domain]}", "text": text,
                     "label": label, "pair_id": pd.NA})
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["label"] = df["label"].astype("int64")
    df["pair_id"] = df["pair_id"].astype("Int64")
    return df
