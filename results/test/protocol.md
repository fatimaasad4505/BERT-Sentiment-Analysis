# Phase 4 test-evaluation protocol

Written 2026-12-06, **before** the test split was loaded or predicted on. The validation reproduction
gate (`results/test/validation_reproduction.json`) passed first: all five models reproduce their
stored Phase 2/3 validation predictions (100% agreement), and `n_tokens` is identical for both transformers.

## Models (frozen, evaluated exactly as saved)

| key | model | file | sha256 |
|---|---|---|---|
| nb | TF-IDF + Naive Bayes | `models/baselines/nb.joblib` | `b989398a0932ab9c0550a7521d703bc39854c44905f2d6d01f25135d93e7ca3a` |
| lr | TF-IDF + Logistic Regression | `models/baselines/lr.joblib` | `c4ef288a82f9524000a0f3bfa1048e60d492ceecda65e8ae774bf1d612dca860` |
| svm | TF-IDF + Linear SVM | `models/baselines/svm.joblib` | `b4389d0738f7788bfbdb56860661bcc5bbed8adcb0bb8a46d542cd2f0d08492d` |
| distilbert | DistilBERT, run `p3_distilbert_L256_head_tail_lr2e-5_s42` | `models/bert/p3_distilbert_L256_head_tail_lr2e-5_s42/model.safetensors` | `ca26707c737958893291296945c0e4d80aa5ce661dc58a079c82b6aa8bf2721c` |
| bert | BERT-base, run `p3_bert_L256_head_tail_lr2e-5_s42` (`selection.json: best_bert`) | `models/bert/p3_bert_L256_head_tail_lr2e-5_s42/model.safetensors` | `bb3d84c0371660e60e81ac21a0a5ac5831b71ae1fb61237e0f25b01f51479064` |

## Inputs

- Baselines: `clean_classical(text)` computed from the raw `text` column.
- BERT and DistilBERT: `text_clean`, no further processing.
- Transformers: `max_len` = 256 and truncation strategy = `head_tail` (first 64 + last 190 tokens), read
  from each run's `config.json`. fp16 autocast on the GPU, batch 64, batches in test-split order.
- Predictions of different models are joined on `review_id`.

## Decision rule

Transformers predict positive iff `prob_pos >= 0.5` (argmax). Baselines use their own `predict`.
No threshold is tuned.

## What will be reported (all on the 25,000 test reviews, once)

1. Per model: accuracy, precision, recall, F1 (positive = 1), ROC-AUC, confusion matrix; 95% percentile
   bootstrap intervals for accuracy and F1 (1,000 resamples, seed 42, one shared resampling matrix);
   validation accuracy/F1 and the test - val change. (`test_metrics.csv/json`)
2. Significance: exact McNemar for BERT vs DistilBERT, SVM, LR, NB (b, c, p; Holm-adjusted over these
   four); paired-bootstrap F1 difference for BERT - SVM and BERT - DistilBERT (mean, 95% interval,
   share of resamples <= 0). (`significance.csv/json`)
3. Overlap sensitivity: accuracy and F1 per model after removing test rows whose Phase 1 duplicate key
   (`clean_light(text).lower()`) occurs in train or val (expected 123 rows, checked against the manifest).
   (`overlap_sensitivity.csv`)
4. Efficiency: training time and hardware, GPU ms per 1k reviews (transformers, full test pass incl.
   tokenisation), CPU ms per 1k reviews (1,000-review stratified test subset, single process,
   preprocessing included; fp32 for transformers; median of 3 for baselines), model size, number of
   learned weights. (`efficiency.csv`)
5. Per-review predictions and scores for all five models. (`test_predictions.parquet`)

## Success criteria (from the project plan)

- TF-IDF + Logistic Regression: test accuracy about 0.88-0.90.
- BERT: test accuracy >= 0.93.
Whether each is met is reported as observed.

## Commitment

No model, setting or threshold will be changed after test results are seen; results are reported as
they come out. `src/test_eval.py` writes `TEST_EVAL_DONE.json` last and refuses to run again if it exists.
