"""Project-wide constants. No logic beyond directory creation."""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

SEED = 42
DATASET_NAME = "stanfordnlp/imdb"
VAL_FRACTION = 0.10
LABEL_NAMES = {0: "negative", 1: "positive"}
BERT_MODEL_NAME = "bert-base-uncased"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
EDA_DIR = RESULTS_DIR / "eda"
EDA_FIGURES_DIR = FIGURES_DIR / "eda"
MANIFEST_PATH = RESULTS_DIR / "data_split_manifest.json"

CLASS_COLORS = {0: "#d62728", 1: "#2ca02c"}
SPLIT_COLORS = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#7f7f7f"}


def ensure_dirs() -> None:
    """Create all runtime directories if missing."""
    for d in (DATA_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, EDA_DIR,
              EDA_FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
