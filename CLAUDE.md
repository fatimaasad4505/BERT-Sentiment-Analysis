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
| Phase 3 benchmark | `.venv/Scripts/python.exe -m src.train --benchmark` | `.\.venv\Scripts\python.exe -m src.train --benchmark` |
| Phase 3 smoke | `.venv/Scripts/python.exe -m src.experiments run --smoke --out-root data/smoke` | `.\.venv\Scripts\python.exe -m src.experiments run --smoke --out-root data/smoke` |
| Phase 3 full queue | `.venv/Scripts/python.exe -m src.experiments run > data/logs/phase3_run.log 2>&1` | `.\.venv\Scripts\python.exe -m src.experiments run *> data\logs\phase3_run.log` |
| Phase 3 status | `.venv/Scripts/python.exe -m src.experiments status` | `.\.venv\Scripts\python.exe -m src.experiments status` |
| One run | `.venv/Scripts/python.exe -m src.train --model bert --strategy head_tail [--n-train N] [--no-save-model] [--force]` | `.\.venv\Scripts\python.exe -m src.train --model bert --strategy head_tail` |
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

## Phase 3 rules
1. The test split must not be loaded, predicted on, or read anywhere in Phase 3 code. All Phase 3 code calls `load_splits(("train", "val"))`.
2. Every choice (truncation strategy, best checkpoint) is made on validation F1 only, using the selection rule below.
3. BERT input text is `text_clean`. Never lowercased by hand, never with stop words or punctuation removed.
4. Seed 42 everywhere. Learning-curve subsets are drawn with `make_debug_subset(train, n, seed=42)`.
5. Training runs only through `src/train.py` / `src/experiments.py` from the shell, never in a notebook. Never fall back to CPU training: if CUDA is unavailable, abort.
6. Total GPU training time in this phase must stay under 2 hours.
7. No new dependencies. If something seems to need a new package, stop and ask.
8. No pushes: no `git push`, no Hugging Face login, no `push_to_hub`. Downloading the public `bert-base-uncased` and `distilbert-base-uncased` weights is allowed.
9. Use the API of the INSTALLED transformers version (5.26.0: `processing_class`, `eval_strategy`, `train_sampling_strategy="group_by_length"` replaces `group_by_length`; tokenizers have no `build_inputs_with_special_tokens`, so `src/bert_data.py` builds `[CLS] ids [SEP]` itself).

Phase 3 facts:
- `run_id = p3_{model}_L{max_len}_{strategy}_lr{lr}_s{seed}` (+ `_n{n_train}` for learning-curve runs), e.g. `p3_bert_L256_head_lr2e-5_s42`.
- 5 planned runs, in order: (1) bert head, (2) bert head_tail, (3) distilbert with the best strategy, (4) bert best strategy n_train=1000, (5) same n_train=5000. Runs 3-5 are blocked until runs 1-2 are done; runs 4-5 are not saved (`--no-save-model`).
- Selection rule: highest validation F1 (4 decimals); ties -> higher accuracy -> `head`. Written to `results/bert/selection.json` (`best_bert` is the final BERT for Phase 4).
- Truncation (max_len 256, token budget 254 + CLS/SEP): `head` = first 254 tokens; `head_tail` = first 64 + last 190 tokens.
- Fine-tuning: lr 2e-5, 2 epochs, batch 16, fp16, 10% linear warmup, weight decay 0.01, eval + checkpoint every 1/4 epoch, early stopping patience 4, best checkpoint by val F1.
- Run folder `results/bert/runs/<run_id>/`: `config.json`, `log_history.json`, `train_log.jsonl`, `val_predictions.parquet` (validation order), and `metrics_val.json` = completion marker (written last). Done runs are skipped, runs with a `checkpoint-*` folder in `data/checkpoints/<run_id>/` resume.
- Models (gitignored): `models/bert/<run_id>/`. `results/bert/` and `results/experiments_log.csv` are committed. `results/bert/benchmark.json` holds the speed benchmark.
- Pitfalls found: `USE_HUB_KERNELS=NO` is set in `src/config.py` (v5 otherwise downloads Hub kernels for DistilBERT and gets rate-limited); v5 also length-groups the eval sampler under `group_by_length`, so `src/train.py` uses a sequential-eval Trainer subclass (otherwise `predict()` is not in dataset order); a resumed run's `train_time_s` only covers the time after the resume.

## Phase 4 rules
1. The test split is scored exactly once. Only `src/test_eval.py` may produce predictions on it. It writes `results/test/TEST_EVAL_DONE.json` as its last action and refuses to run again if that file exists, unless `--force` is passed. Never pass `--force` without my explicit approval in chat.
2. Nothing is chosen or changed after seeing test results: no model, checkpoint, hyperparameter, truncation strategy, preprocessing or decision threshold. Decision rule: transformers predict positive when `prob_pos >= 0.5` (argmax); baselines use their own `predict`.
3. Models are evaluated exactly as saved. BERT and DistilBERT run_ids are read from `selection.json`; `max_len` and truncation strategy are read from each run's `config.json` (never hard-coded). Transformers take `text_clean`; baselines take `clean_classical(text)` computed from the raw `text` column.
4. Predictions from different models are always joined on `review_id`, never by row position.
5. The validation reproduction gate must pass before the test split is loaded. If it fails, stop and ask.
6. No training. No new dependencies (if something seems to need one, stop and ask). No `git push`, no Hugging Face login, no `push_to_hub`.
7. Use the API of the installed library versions.
8. Do not modify `results/experiments_log.csv`, any Phase 1-3 result file, or any file under `models/`.

Do not use `Trainer` for inference (a length-grouped sampler shuffles `predict()` rows); `src/inference.py` (`load_transformer`, `predict_transformer`, `load_baseline`, `predict_baseline`, `model_fingerprints`) is the reusable, test-split-independent inference code (Phase 5 demo).

## Phase 4C modules and files
- `src/inference.py`: `load_transformer`, `predict_transformer`, `load_baseline`, `predict_baseline`, `model_fingerprints` (CPU fp32 or GPU fp16; never touches the test split).
- `src/explain.py`: `occlusion_attributions(text, model, tokenizer, max_len, strategy, device, fp16, batch_size)` (word deletion; at most 300 words; one forward pass per word), `top_words`, `select_examples` (6 test examples from BERT predictions), plotting helpers, and the `python -m src.explain` CLI. It asserts `model_fingerprints()` equals `TEST_EVAL_DONE.json`, checks that the full-text `prob_pos` of the 6 examples matches `test_predictions.parquet` within 0.01, and never uses test predictions for a metric. Occlusion is a per-input view of this model's output, not a full explanation (unreliable when words interact, e.g. "not ... good"; saturated for very confident predictions).
- `src/robustness.py`: the 28 hand-written sentences (`NEGATION_PAIRS`, `SARCASM`, `OUT_OF_DOMAIN`, `robustness_frame()`); illustrations, not rates. Transformers get `clean_light(text)`, baselines raw text.
- `results/explain/` (committed): `attributions.json`, `robustness_predictions.csv`, `robustness_summary.csv`. Figures 09/10 in `results/figures/test/`; `results/test/evaluation_findings.md` and `evaluation_summary.json` are finalised by notebook section 11.
- Command: `.venv/Scripts/python.exe -m src.explain > data/logs/phase4c_explain.log 2>&1` (PowerShell: `.\.venv\Scripts\python.exe -m src.explain *> data\logs\phase4c_explain.log`).

`results/test/` (committed):
- `protocol.md`: written before the run: models, sha256 fingerprints, inputs, metrics, success criteria.
- `validation_reproduction.json`: gate table (stored vs re-computed validation predictions).
- `test_predictions.parquet`: per test review `review_id, label, n_tokens, in_train_overlap, pred_<m>, score_<m>` for nb, lr, svm, distilbert, bert.
- `test_metrics.csv/json`: accuracy/F1 with bootstrap CIs, precision, recall, ROC-AUC, val and test-val deltas (json adds confusion matrices).
- `significance.csv/json`: exact McNemar (BERT vs others, Holm-adjusted) and paired-bootstrap F1 differences.
- `overlap_sensitivity.csv`: metrics without the 123 train/val-overlap test rows.
- `efficiency.csv`: train time/hardware, GPU and CPU ms per 1k, size, learned weights.
- `TEST_EVAL_DONE.json`: done marker (fingerprints, versions, hardware, files written).

Phase 4 commands: validation gate `.venv/Scripts/python.exe -m src.test_eval --check-val` (PowerShell: `.\.venv\Scripts\python.exe -m src.test_eval --check-val`); the one test run `.venv/Scripts/python.exe -m src.test_eval > data/logs/phase4_test_eval_run.log 2>&1` (PowerShell: `.\.venv\Scripts\python.exe -m src.test_eval *> data\logs\phase4_test_eval_run.log`). It is already done; do not rerun.

## Phase 5 rules
1. No training. All demo code must run on CPU in fp32 on a machine without CUDA.
2. The test split is not loaded or read anywhere in Phase 5. Checks use validation only.
3. Never modify anything under `models/bert/` or `models/baselines/`, or any Phase 1-4 result file. Do not change the behaviour of existing public functions (in particular `occlusion_attributions`, `predict_transformer`, `load_transformer`). Add new functions instead. All existing tests must pass unchanged.
4. The only new dependency allowed in Phase 5 is `gradio`, installed in Session 5C.
5. Course-only decision (2026-12-07): no Hugging Face publishing (no model repos, no Space, no model cards, no `hf` login). The demo runs locally; the code goes to GitHub and `models/demo/` travels by USB.
6. The demo import path (`src.demo_model`, `src.explain` and everything they import) must not import `datasets`, `sklearn`, `matplotlib`, `seaborn` or `jupytext`. (`src.data` therefore imports sklearn lazily; `src.data.CLASSICAL_STOP_WORDS` is a lazy module attribute backed by `_classical_stop_words()`.)
7. Use the API of the installed library versions (torch 2.15.0, transformers 5.26.0, tokenizers 0.23.3, huggingface_hub 2.6.0).
8. (Phase 5B exception to rule 6) scikit-learn, scipy and joblib may now be imported, but only by `src/demo_baselines.py`, `src/demo_registry.py` and modules that only they import. `src.demo_model` and `src.explain` must stay free of `sklearn`. `datasets`, `matplotlib`, `seaborn` and `jupytext` stay forbidden on the whole demo path.

## Phase 5A modules and files
- `src/export_demo.py`: `export_demo_model(key, force)` copies `models/bert/<run_id>/` byte for byte (`shutil.copy2`) to `models/demo/<key>/`, except `training_args.bin` (training-only pickle, listed in `omitted_files`). `config.json` is rewritten only if `id2label`/`label2id` differ from `LABEL_NAMES` (they did not, so it is byte-identical). The weight sha256 must equal `TEST_EVAL_DONE.json` or the export is deleted. `verify_demo_export()` and `time_demo()` write `results/demo/export_check.json` and `results/demo/cpu_timing.json`.
- `src/demo_model.py`: `DemoModel`, `resolve_model_source`, `load_demo_model`, `validate_text`, `truncation_note`, `predict_one`, `explain_one` (CPU fp32, batch size 1; `clean_light` is applied inside `predict_one`).
- `src/explain.py` (new): `segment_text`, `occlusion_highlights` (log-odds occlusion on the user's original text, `clip` to [1e-6, 1-1e-6]; positive = towards positive), `normalise_for_display`. `occlusion_attributions` is unchanged.
- `models/demo/<key>/` (gitignored): model, tokenizer and `demo_config.json` (run_id, max_len, strategy, label names, test/val metrics from Phase 4, weight sha256, `explain_max_words` set by the timing step).
- `results/demo/` (committed): `export_check.json`, `cpu_timing.json`. `requirements-demo.txt`: CPU-only pins for the demo laptop (gradio added in 5C).
- Config: `DEMO_MODELS_DIR`, `DEMO_RESULTS_DIR`, `DEMO_MODEL_KEYS`, `DEMO_DEFAULT_MODEL`, `HF_REPO_NAMES` (only used if `resolve_model_source` is given a Hub user), `EXPLAIN_CAP_CANDIDATES`, `EXPLAIN_TIME_LIMIT_S` (10 s), `DEMO_MAX_CHARS` (10,000).
- Commands (Git Bash / PowerShell): `.venv/Scripts/python.exe -m src.export_demo export [--force]`, `... verify`, `... timing` (PowerShell: `.\.venv\Scripts\python.exe -m src.export_demo export`, etc.).

## Phase 5B modules and files
- `src/demo_baselines.py`: `DemoBaseline`, `load_demo_baseline(key, folder)` (raises `RuntimeError` if the installed sklearn differs from `info["sklearn_version"]`; local folders only), `baseline_scores` (`pred, prob_pos, score`; `prob_pos` is None for the SVM; score = clipped log-odds for lr/nb, `decision_function` margin for svm), `predict_one_baseline`, `explain_one_baseline` (occlusion in score units, up to 300 words). Baselines take raw text; `clean_classical` is applied inside.
- `src/demo_registry.py`: one interface for all 5 models: `load_any`, `predict_any`, `explain_any`, `confidence_text`, `compare_all` (DataFrame, `DEMO_ALL_KEYS` order), `agreement_sentence`. Every `predict_any` result has the keys `key, display_name, kind, pred, label, prob_pos, score, score_kind, n_tokens, n_words, truncation_note, latency_ms`.
- `src/explain.py`: new `occlusion_with_scorer(text, scorer, max_words)` (model-agnostic; `occlusion_highlights` unchanged).
- `models/demo/{svm,lr,nb}/` (gitignored): `model.joblib` (byte copy of `models/baselines/<key>.joblib`, sha256 checked against `TEST_EVAL_DONE.json`) + `demo_config.json`. Every `demo_config.json` (transformers too) has `kind` ("transformer" / "classical") and `score_kind` ("log_odds" for bert, distilbert, lr, nb; "margin" for svm). The demo laptop must have the sklearn version in `requirements-demo.txt`.
- `results/demo/baseline_export_check.json` (equivalence checks on validation), `results/demo/cpu_timing.json` (new `"baselines"` key).
- Config: `DEMO_TRANSFORMER_KEYS`, `DEMO_BASELINE_KEYS`, `DEMO_ALL_KEYS`, `BASELINE_EXPLAIN_MAX_WORDS` (300).
- Commands (Git Bash; PowerShell: `.\.venv\Scripts\python.exe -m ...`): `.venv/Scripts/python.exe -m src.export_demo export-baselines [--force]`, `... verify-baselines`, `... timing-baselines`.

## Phase 5C modules and files
- `src/demo_app.py`: pure handlers (`load_models`, `resolve_hub_user`, `predict_handler`, `explain_handler`, `compare_handler`, `about_markdown`, `header_markdown`, `LEGEND_MD`). Imports gradio (for `gr.Error`); all model access via `src.demo_registry`. `load_models` skips missing non-BERT models with a warning, raises if BERT is missing.
- `app/app.py`: Gradio Blocks UI (gradio 6.33.0, `requirements*.txt` pin `gradio` and `gradio_client`). Finds the folder that contains `src/`; `examples.json` next to it. CLI `--host --port --models --hub-user --open`; models load in `main()` only, CPU fp32; never `share=True`. API names `/predict`, `/explain` (concurrency 1), `/compare`. Word scores are mapped to categories by `score_to_label` (>=0.5 "strong +", 0.15-0.5 "+", within 0.15 None, then "−", "strong −") and coloured through `HIGHLIGHT_COLOR_MAP` (green = towards Positive, red = towards Negative, darker = stronger). The negation example is the flipped sentence BERT gets right and most of the other 4 models get wrong (ties: lowest pair_id).
- `app/examples.json` (committed), built by `scripts/build_examples.py`: 6 examples (positive, negative, negation, sarcasm_failure, out_of_domain, long_review) with `predictions_at_build` for all 5 models. Uses validation and hand-written data only.
- `scripts/check_demo.py` (offline; sha256, sklearn version, 6x5 predictions must equal `predictions_at_build`, timings; exit 1 on FAIL), `scripts/setup_demo.ps1 [-SkipInstall]`, `scripts/run_demo.ps1 [-Port]`, `docs/DEMO_LAPTOP.md`.
- `.venv-demo/` (gitignored): CPU-only venv built from `requirements-demo.txt` (`torch 2.15.0+cpu`). `tests/test_app.py` includes a slow live test (port 7861; set `DEMO_TEST_PYTHON` to run the app with another interpreter).
- Commands (Git Bash; PowerShell: `.\.venv\Scripts\python.exe ...`): app `.venv/Scripts/python.exe app/app.py [--port 7861]`; examples `.venv/Scripts/python.exe scripts/build_examples.py`; check `.venv-demo/Scripts/python.exe scripts/check_demo.py` (PowerShell: `.\.venv-demo\Scripts\python.exe scripts\check_demo.py`); laptop `.\scripts\setup_demo.ps1`, `.\scripts\run_demo.ps1`.

## Phase 5C2 modules and files
- `src/preprocess_steps.py`: `Step` dataclass (`key, title, explanation, display, table, stats, output`), `classical_steps(text, lr_pipeline, upto, validate)` (11 steps) and `bert_steps(text, tokenizer, model, max_len, strategy, upto, validate)` (7 steps), `make_steps`, `STEP_TITLES`, `STEP_COLOR_MAP`, `LABEL_HELP`. Each step is computed from the previous step's `output`. Real functions are unchanged; the steps reimplement their logic and are proven equal by tests. Classical order follows the real `clean_classical`: HTML (entities + `<br />`) -> whitespace (= `clean_light`) -> lowercase -> expand contractions -> letters only -> split -> stop words (negations kept) -> fragments (= `clean_classical`) -> TF-IDF features -> LR contributions (exact, sum = log-odds). BERT: raw -> `clean_light` -> WordPiece -> truncation (`truncate_ids`) -> [CLS]/[SEP] -> ids + mask (= `encode_texts`) -> `predict_any`.
- `src/demo_app.py` (new): `walkthrough_step/all/reset`, `button_flags`, `step_button_labels`, `preprocess_step_api`, `preprocess_all_api`, `dataset_prep_markdown` (numbers read from `results/data_split_manifest.json` and `TEST_EVAL_DONE.json`, graceful if missing), `legend_markdown`.
- `app/app.py`: tab "Try the models" (unchanged) + tab "How we preprocess text" (pipeline radio, review box, examples, one button row per pipeline, Show all / Reset; step k+1 unlocks after step k; changing review/pipeline resets). API names `/preprocess_step` (pipeline, text, step) and `/preprocess_all` via `gr.api`; UI clicks are `api_name=False`. The chain is recomputed up to step k on each click (cheap); `gr.State` holds the unlocked count and the shown panels.
- Tests: `tests/test_preprocess_steps.py` (slow: all 2,491 validation reviews, classical chain equals `clean_light`, `clean_classical`, `tfidf.transform` exactly and `predict_proba` within 1e-12; 200 validation reviews, BERT ids/mask equal `encode_texts`, truncation counts equal `truncate_ids`; model output equals `predict_one`), plus handler tests and live API checks in `tests/test_app.py`.
- `src` modules on the app's import path: `src`, `bert_data`, `config`, `data`, `demo_app`, `demo_baselines`, `demo_model`, `demo_registry`, `explain`, `inference`, `preprocess_steps` (no `datasets`/`matplotlib`/`seaborn`/`jupytext`). The walkthrough also reads `results/data_split_manifest.json` and `results/test/TEST_EVAL_DONE.json` (optional, shown if present); both are tracked in git.

## Status
Phase 1A done (2026-12-04) — splits built: train 22,411 (11,188 neg / 11,223 pos), val 2,491 (1,243 / 1,248),
test 25,000 (12,500 / 12,500). Dedupe: 98 train duplicate rows dropped, 0 conflicting-label groups, 201 duplicate rows
in test (kept), 123 test rows overlap with train (kept). Next: Phase 1B EDA.

Phase 1B done (2026-12-04) — EDA complete; key finding: 13.3% of train reviews exceed 512 tokens, 41.3% exceed 256 (truncating at 512 discards 11.0% of tokens, at 256 31.8%). Review length does not differ by sentiment (rank-biserial r = 0.001). Next: Phase 2 classical baselines.

Phase 2A done (2026-12-05) — best CV F1 (5-fold, train): NB 0.8807, LR 0.9014, SVM 0.9021; val acc: NB 0.8764, LR 0.8936, SVM 0.8948; best baseline: TF-IDF + Linear SVM (val F1 0.8966, ROC-AUC 0.9600). Next: Phase 2B analysis notebook.

Phase 2 done (2026-12-05) — best baseline TF-IDF + Linear SVM: val acc 0.8948, F1 0.8966; BERT target to beat: F1 > 0.8966 on validation. Next: Phase 3 BERT fine-tuning.

Phase 3A done (2026-12-05) — best BERT `p3_bert_L256_head_tail_lr2e-5_s42`: val acc 0.9285, F1 0.9292; DistilBERT F1 0.9196; SVM baseline F1 0.8966; total GPU train time 18.7 min. Next: Phase 3B analysis notebook.

Phase 3 done (2026-12-05) — final BERT `p3_bert_L256_head_tail_lr2e-5_s42`: val acc 0.9285, F1 0.9292; DistilBERT F1 0.9196; SVM F1 0.8966. Next: Phase 4 evaluation on the test set (once).

Phase 4A done (2026-12-06) — test: BERT acc 0.9395 / F1 0.9402 [0.9372, 0.9432]; DistilBERT F1 0.9283; best baseline SVM F1 0.8914; BERT vs SVM McNemar p = 8.1e-126 (Holm 1.6e-125). Next: Phase 4B evaluation notebook.

Phase 4B done (2026-12-06) — evaluation notebook sections 0–8; top BERT error causes: mixed_sentiment 18, sarcasm_irony 5, comparison_to_other_works 5 (of 40 tagged errors; label_noise 4, verdict_truncated 3). Next: Phase 4C explainability and robustness.

Phase 4 done (2026-12-06) — test: BERT acc 0.9395 / F1 0.9402; DistilBERT F1 0.9283; best baseline TF-IDF + Linear SVM F1 0.8914; negation pairs flipped correctly: BERT 7/8, SVM 2/8. Next: Phase 5 demo app.

Phase 5A done (2026-12-06) — demo export verified (weights sha256 equal to TEST_EVAL_DONE.json; 200-review validation checks pass for both models); CPU latency (median, 222-token review) BERT 333 ms / DistilBERT 163 ms per review; explanation word limit (10 s) BERT 60 / DistilBERT 100. Next: Phase 5B classical baselines in the demo.

Phase 5B done (2026-12-06) — all 5 models behind one interface; baseline exports identical to Phase 2 (predictions identical, max |Δscore| 0.0 on all 2,491 validation reviews); baseline CPU latency 0.5–1.1 ms per review (median), 300-word explanation 0.05 s. Next: Phase 5C Gradio app.

Phase 5C done (2026-12-06) — Gradio app with 5 models + compare-all runs offline on CPU from a fresh venv; check_demo all PASS. Next: Phase 5C2.

Phase 5C2 done (2026-12-07) — preprocessing walkthrough tab; step chains proven equal to the real pipelines on validation. Next: Phase 5D handover (README, fresh-clone check, GitHub push).

Phase 5 handover (2026-12-07) — course-only decision: no Hugging Face publishing (no model repos, Space or model cards); the laptop gets code with `git clone` and `models/demo/` (682 MB) from a USB drive; fallback order on presentation day: local app, then a recorded video. Fresh-clone rehearsal (clone in a path with a space, own `.venv-demo`, `models/demo` copied with robocopy, `setup_demo.ps1 -SkipInstall`): `check_demo.py` ALL CHECKS PASSED (13 checks); live app test on port 7863 passed (both tabs' endpoints). Test-only fixes from the rehearsal: `DEMO_TEST_PORT` env var and the log folder is created in `tests/test_app.py`. README rewritten (`README.md`). Phase 5 done (2026-12-07) — course-only; demo verified from a fresh clone; pushed to GitHub https://github.com/fatimaasad4505/BERT-Sentiment-Analysis. Next: report and slides.
