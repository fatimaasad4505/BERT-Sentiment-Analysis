# CLAUDE.md — BERT Sentiment Analysis on IMDb

## Project
University Introduction to Data Science project: classify IMDb reviews as positive/negative by fine-tuning
`bert-base-uncased`, compared against classical TF-IDF baselines. Dataset: Hugging Face `stanfordnlp/imdb`
(25,000 train / 25,000 test, balanced; label 0 = negative, 1 = positive; the "unsupervised" split is ignored).
Machine: native Windows, NVIDIA RTX 3070 8 GB.

Plan:
1. **Phase 1 — EDA & data prep** (1A: env + data pipeline; 1B: EDA notebook)
2. **Phase 2 — Classical baselines** (TF-IDF + linear models)
3. **Phase 3 — BERT fine-tuning**
4. **Phase 4 — Evaluation & explainability**
5. **Phase 5 — Gradio demo**

## Non-negotiable rules
1. Random seed is 42 everywhere (Python `random`, NumPy, `transformers.set_seed` where relevant, dataset splitting).
2. The 25k test split is never used for any decision. It is only loaded, lightly cleaned, saved, and reported on (counts, duplicates). Never drop or alter test rows.
3. Text for BERT stays mostly raw: only HTML line breaks and whitespace are normalised. No lowercasing, no punctuation removal, no stop-word removal for BERT text.
4. Negation words must never be removed by any cleaning function.
5. All logic lives in `src/`. Notebooks (later) only import and call it.
6. Every dependency you install is pinned to its exact installed version in `requirements.txt`.
7. Do not push to any remote, create a GitHub repo, or log in to Hugging Face. Local git only.
8. Windows rules:
   a. Always run Python through the venv interpreter explicitly: `.venv/Scripts/python.exe -m <module>` (e.g. `.venv/Scripts/python.exe -m pip ...`, `.venv/Scripts/python.exe -m pytest`). Never rely on `source activate` or on a bare `python`/`pip` on PATH.
   b. Every file open/read/write passes `encoding="utf-8"` explicitly (Windows defaults to cp1252 and the reviews contain non-ASCII characters). pandas/JSON writes included.
   c. Build every path with `pathlib.Path`; never hard-code `/` or `\` separators in strings.
   d. Any code that uses multiprocessing (`datasets.map(num_proc=...)`, DataLoader `num_workers>0`) must only run under an `if __name__ == "__main__":` guard in a script, never in a notebook. In notebooks and library defaults, use `num_proc=None` / `num_workers=0`.

## Platform
Native Windows (not WSL). Shell commands run in Git Bash. Always call `.venv/Scripts/python.exe -m ...`
and follow Windows rules 8a–8d above. Python 3.12, torch `2.15.0+cu134`.

## Key commands
| Task | Git Bash | PowerShell |
|---|---|---|
| Build data | `.venv/Scripts/python.exe -m src.data` | `.\.venv\Scripts\python.exe -m src.data` |
| Rebuild data | `.venv/Scripts/python.exe -m src.data --force` | `.\.venv\Scripts\python.exe -m src.data --force` |
| All tests | `.venv/Scripts/python.exe -m pytest -q` | `.\.venv\Scripts\python.exe -m pytest -q` |
| Fast tests | `.venv/Scripts/python.exe -m pytest -q -m "not slow"` | `.\.venv\Scripts\python.exe -m pytest -q -m "not slow"` |
| Baselines smoke run | `.venv/Scripts/python.exe -m src.baselines --subset 2000 --cv 3 --out-root data/smoke --force` | `.\.venv\Scripts\python.exe -m src.baselines --subset 2000 --cv 3 --out-root data/smoke --force` |
| Baselines full run | `.venv/Scripts/python.exe -m src.baselines --force > data/logs/baselines_full.log 2>&1` | `.\.venv\Scripts\python.exe -m src.baselines --force *> data\logs\baselines_full.log` |
| Lint | `.venv/Scripts/python.exe -m ruff check .` | `.\.venv\Scripts\python.exe -m ruff check .` |

Human activation in PowerShell: `.\.venv\Scripts\Activate.ps1`
(if blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`).

## Notebook convention (all phases)
Notebooks are authored as jupytext percent-format `.py` files in `notebooks/`, paired to `.ipynb`, and executed with
`.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=bert-imdb <notebook>.ipynb`.
Executed `.ipynb` files with outputs are committed. Notebooks never use multiprocessing (`num_proc`/`num_workers` stay
at None/0); long GPU training goes in `src/train.py` with a `__main__` guard.

## Data contract
`data/processed/{train,val,test}.parquet` (gitignored; rebuild with `src.data`), columns exactly
`review_id, text, text_clean, label` (label int64), sorted by `review_id` (`train_00000`, `test_00000`, ... using the original HF index).
- `text`: raw review, untouched.
- `text_clean`: `clean_light(text)` — HTML `<br />` → space, entities unescaped, whitespace collapsed. **Use for BERT and display.**
- `clean_classical(text)`: lowercase, contractions expanded, letters only, then single-letter tokens and `CONTRACTION_FRAGMENTS` (`ve`, `re`, `ll`) dropped (so `film's` → `film`, not `film s`), then stop words removed except `NEGATIONS` (negations always survive; `n't` is expanded to `not` first). **For TF-IDF only**; computed on the fly, not stored.
Train is deduplicated (key = `clean_light(text).lower()`; conflicting-label groups dropped entirely, else first kept);
val is a stratified 10% of deduped train (seed 42); test is never filtered.
`results/data_split_manifest.json` (committed) records counts, dedupe stats, library versions, fingerprints and SHA-256 hashes.
Helpers: `load_splits()`, `make_debug_subset(df, n)`.

## Phase 2 rules
1. The test split must not be loaded, predicted on, or read anywhere in Phase 2 code. Baseline test metrics are computed once in Phase 4. To enforce this, `src/data.py` has `load_splits(splits: Sequence[str] = ("train", "val", "test"))`. It loads only the named splits and raises `ValueError` for unknown names. All Phase 2 code calls `load_splits(("train", "val"))`.
2. Model selection (hyperparameters) uses only 5-fold cross-validation on the train split. Validation is used only to report the final, already-selected models. Never choose anything based on validation scores.
3. Selection metric is binary F1 with positive label 1 (`scoring="f1"`). Seed 42 everywhere (`random_state=42` on CV splitter and every estimator that accepts it).
4. Baselines consume `clean_classical(text)` (computed from the raw `text` column). The saved pipelines expect already-cleaned text as input. Document this in `CLAUDE.md`.
5. No new dependencies. Use scikit-learn, scipy, numpy, pandas and joblib (bundled with scikit-learn). If something seems to need a new package, stop and ask.
6. Do not push to any remote. Local git only.

Baseline pipelines in `models/baselines/*.joblib` (gitignored) expect **`clean_classical(text)` input**, not raw text:
`joblib.load(path).predict([clean_classical(t) for t in raw_texts])` (helper: `src.baselines.prepare_classical_text`).

Experiments log `results/experiments_log.csv` (committed, shared by all phases; one row per `run_id`, re-running replaces the row).
Columns, in order: `run_id, timestamp_utc, phase, model, params_json, n_train, n_val, val_accuracy, val_precision,
val_recall, val_f1, val_roc_auc, train_time_s, predict_ms_per_1k, model_size_mb, git_commit, notes`.
`run_id` convention: `p2_<model>` (`p2_nb`, `p2_lr`, `p2_svm`); Phase 3 will use `p3_<name>`. `git_commit` is the short HEAD
hash, with `-dirty` appended when the tree had uncommitted changes at run time. Smoke runs never write to the log.

## Status
Phase 1A done (2026-12-04) — splits built: train 22,411 (11,188 neg / 11,223 pos), val 2,491 (1,243 / 1,248),
test 25,000 (12,500 / 12,500). Dedupe: 98 train duplicate rows dropped, 0 conflicting-label groups, 201 duplicate rows
in test (kept), 123 test rows overlap with train (kept). Next: Phase 1B EDA.

Phase 1B done (2026-12-04) — EDA complete; key finding: 13.3% of train reviews exceed 512 tokens, 41.3% exceed 256 (truncating at 512 discards 11.0% of tokens, at 256 31.8%). Review length does not differ by sentiment (rank-biserial r = 0.001). Next: Phase 2 classical baselines.

Phase 2A done (2026-12-05) — best CV F1 (5-fold, train): NB 0.8807, LR 0.9014, SVM 0.9021; val acc: NB 0.8764, LR 0.8936, SVM 0.8948; best baseline: TF-IDF + Linear SVM (val F1 0.8966, ROC-AUC 0.9600). Next: Phase 2B analysis notebook.

Phase 2 done (2026-12-05) — best baseline TF-IDF + Linear SVM: val acc 0.8948, F1 0.8966; BERT target to beat: F1 > 0.8966 on validation. Next: Phase 3 BERT fine-tuning.
