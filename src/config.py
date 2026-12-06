"""Project-wide constants. No logic beyond directory creation."""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# transformers v5 downloads "hub kernels" (e.g. DistilBERT activation) from the Hub at train time;
# that needs network/auth and gets rate-limited, so use the plain PyTorch implementations.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

SEED = 42
DATASET_NAME = "stanfordnlp/imdb"
VAL_FRACTION = 0.10
LABEL_NAMES = {0: "negative", 1: "positive"}
BERT_MODEL_NAME = "bert-base-uncased"
DISTILBERT_MODEL_NAME = "distilbert-base-uncased"
HF_MODEL_NAMES = {"bert": BERT_MODEL_NAME, "distilbert": DISTILBERT_MODEL_NAME}

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
EDA_DIR = RESULTS_DIR / "eda"
EDA_FIGURES_DIR = FIGURES_DIR / "eda"
BASELINES_FIGURES_DIR = FIGURES_DIR / "baselines"
MANIFEST_PATH = RESULTS_DIR / "data_split_manifest.json"
BASELINES_RESULTS_DIR = RESULTS_DIR / "baselines"
BASELINES_MODELS_DIR = MODELS_DIR / "baselines"
CACHE_DIR = DATA_DIR / "cache"
LOGS_DIR = DATA_DIR / "logs"
EXPERIMENTS_LOG = RESULTS_DIR / "experiments_log.csv"

# Phase 3 (BERT fine-tuning)
BERT_RESULTS_DIR = RESULTS_DIR / "bert"
BERT_RUNS_DIR = BERT_RESULTS_DIR / "runs"
BERT_MODELS_DIR = MODELS_DIR / "bert"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
PHASE3_LOG = LOGS_DIR / "phase3.log"
MAX_LEN = 256
TRUNCATION_STRATEGIES = ("head", "head_tail")
TRAIN_DEFAULTS = {
    "lr": 2e-5, "epochs": 2, "per_device_train": 16, "grad_accum": 1, "per_device_eval": 64,
    "warmup_fraction": 0.10, "weight_decay": 0.01, "evals_per_epoch": 4,
    "early_stopping_patience": 4, "max_logging_steps": 50, "fp16": True,
}
LEARNING_CURVE_SIZES = (1000, 5000)
GPU_BUDGET_HOURS = 2.0
MIN_FREE_VRAM_GB = 6.5

CV_FOLDS = 5

# Phase 4 (one-time test evaluation)
TEST_RESULTS_DIR = RESULTS_DIR / "test"
TEST_FIGURES_DIR = FIGURES_DIR / "test"
TEST_DONE_MARKER = TEST_RESULTS_DIR / "TEST_EVAL_DONE.json"
EXPLAIN_RESULTS_DIR = RESULTS_DIR / "explain"  # Phase 4C
PHASE4_MODELS = ("nb", "lr", "svm", "distilbert", "bert")
# (low, high, label) in BERT tokens incl. special tokens; upper edges inclusive. Same edges as Phase 2B.
LENGTH_BUCKETS = ((0, 128, "≤128"), (129, 256, "129–256"), (257, 512, "257–512"), (513, None, ">512"))
N_BOOTSTRAP = 1000
INFER_BATCH_GPU = 64
INFER_BATCH_CPU = 32
CPU_TIMING_N = 1000

CLASS_COLORS = {0: "#d62728", 1: "#2ca02c"}
SPLIT_COLORS = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#7f7f7f"}
MODEL_COLORS = {
    "nb": "#9467bd",
    "lr": "#1f77b4",
    "svm": "#17becf",
    "distilbert": "#ff7f0e",
    "bert": "#d62728",
}
MODEL_DISPLAY_NAMES = {
    "nb": "TF-IDF + Naive Bayes",
    "lr": "TF-IDF + Logistic Regression",
    "svm": "TF-IDF + Linear SVM",
    "distilbert": "DistilBERT",
    "bert": "BERT-base",
}

# Phase 5 (CPU demo)
DEMO_MODELS_DIR = MODELS_DIR / "demo"
DEMO_RESULTS_DIR = RESULTS_DIR / "demo"
DEMO_MODEL_KEYS = ("bert", "distilbert")
DEMO_DEFAULT_MODEL = "bert"
# Phase 5B: all five models behind one interface
DEMO_TRANSFORMER_KEYS = ("bert", "distilbert")
DEMO_BASELINE_KEYS = ("svm", "lr", "nb")
DEMO_ALL_KEYS = DEMO_TRANSFORMER_KEYS + DEMO_BASELINE_KEYS
BASELINE_EXPLAIN_MAX_WORDS = 300
HF_REPO_NAMES = {
    "bert": "bert-base-uncased-imdb-sentiment",
    "distilbert": "distilbert-base-uncased-imdb-sentiment",
}
HF_SPACE_NAME = "imdb-sentiment-demo"
EXPLAIN_CAP_CANDIDATES = (150, 100, 60, 40)
EXPLAIN_TIME_LIMIT_S = 10.0
DEMO_MAX_CHARS = 10_000


def ensure_dirs() -> None:
    """Create all runtime directories if missing."""
    for d in (DATA_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, EDA_DIR,
              EDA_FIGURES_DIR, BASELINES_FIGURES_DIR, BASELINES_RESULTS_DIR, BASELINES_MODELS_DIR, CACHE_DIR, LOGS_DIR,
              BERT_RESULTS_DIR, BERT_RUNS_DIR, BERT_MODELS_DIR, CHECKPOINTS_DIR,
              TEST_RESULTS_DIR, TEST_FIGURES_DIR, EXPLAIN_RESULTS_DIR, DEMO_RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
