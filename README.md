# BERT Sentiment Analysis on IMDb

Fine-tuning `bert-base-uncased` to classify IMDb reviews as positive/negative, compared with TF-IDF baselines.

## Setup (Windows, PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If activation is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Build the data
```powershell
python -m src.data          # add --force to rebuild
```
Writes `data/processed/{train,val,test}.parquet` and `results/data_split_manifest.json`.

## Tests
```powershell
python -m pytest -q
```

## Phase 1 — EDA highlights
Notebook: `notebooks/01_eda.ipynb` (helpers in `src/eda.py`); figures in `results/figures/eda/`, numbers in `results/eda/eda_summary.json`, write-up in `results/eda/eda_findings.md`.

- Classes are balanced in every split (train 11,188 neg / 11,223 pos; test 12,500 / 12,500); the only widespread noise is `<br />` (58.6% of train reviews).
- Length is the key constraint: median 222 BERT tokens, but 41.3% of train reviews exceed 256 tokens and 13.3% exceed 512; truncation at 256 / 512 discards 31.8% / 11.0% of all tokens.
- Length is unrelated to sentiment (Mann-Whitney p = 0.90, rank-biserial r = 0.001), so truncation should not bias one class.
- Raw word frequencies are generic and shared across classes; weighted log-odds z-scores (informative Dirichlet prior, df >= 20) surface evaluative words. Negations (`not worth`: 174 neg vs 11 pos) carry signal and are kept.

![BERT token length distribution (train)](results/figures/eda/03_token_length_hist.png)

## Phase 2 — Baseline highlights
Notebook: `notebooks/02_baselines.ipynb` (helpers in `src/baselines.py`, `src/evaluate.py`); figures in `results/figures/baselines/`, numbers in `results/baselines/baselines_summary.json`, write-up in `results/baselines/baselines_findings.md`.

- Best baseline is TF-IDF + Linear SVM: validation accuracy 0.8948, F1 0.8966, ROC-AUC 0.9600 (LR 0.8953 F1, NB 0.8774 F1); BERT must beat F1 > 0.8966 on validation.
- LR and SVM are statistically indistinguishable on validation (exact McNemar, p = 0.607); both beat Naive Bayes (p = 0.008 and 0.005), but validation has only 2,491 reviews.
- Bigrams help in CV (+0.58 to +1.56 F1 points); LR's top-100 features include 8 negation features (`nothing`, `no`, `not worth`, `not recommend`, ...), so the model does use negation.
- Baseline accuracy is not lower on the longest reviews beyond noise (SVM 0.912 above 512 tokens vs 0.920 at <=128; the lowest bucket is 257-512 at 0.879), while 13.2% of validation reviews exceed BERT's 512-token limit.

![Validation metrics by model](results/figures/baselines/02_val_metrics.png)

## Results
### Classical baselines (validation set)
TF-IDF (`clean_classical` text, 50k features) + linear models; hyperparameters chosen by 5-fold CV on train only (F1).
Run with `python -m src.baselines`; artefacts in `results/baselines/`. Test-set results come in Phase 4.

| Model | Best params | Val accuracy | Val F1 | Train time (s) | ms per 1k reviews (clean + predict) |
|---|---|---|---|---|---|
| TF-IDF + Naive Bayes | alpha=0.3, ngram (1,2) | 0.8764 | 0.8774 | 8.2 | 233 |
| TF-IDF + Logistic Regression | C=4, ngram (1,2) | 0.8936 | 0.8953 | 9.0 | 250 |
| TF-IDF + Linear SVM | C=0.3, ngram (1,2) | 0.8948 | 0.8966 | 9.2 | 190 |

## Run the demo (Windows, CPU)
A local Gradio app compares BERT, DistilBERT and the three TF-IDF models on any review, with word highlights.
1. Copy the 5 exported model folders into `models\demo\` (they are not in git).
2. `.\scripts\setup_demo.ps1` creates `.venv-demo`, installs the pinned CPU packages and runs `scripts/check_demo.py`.
3. `.\scriptsun_demo.ps1` starts the app offline at http://127.0.0.1:7860.
Step-by-step guide, demo script and checklist: [docs/DEMO_LAPTOP.md](docs/DEMO_LAPTOP.md).

## Phase 4 — Test results
The 25,000 test reviews were scored once with frozen models (`python -m src.test_eval`; protocol in `results/test/protocol.md`; nothing was changed after seeing results). Transformers: `prob_pos >= 0.5`; intervals are paired percentile bootstraps (1,000 resamples). Train time is on CPU for the baselines and on the RTX 3070 (fp16) for the transformers; GPU ms/1k is a full fp16 pass incl. tokenisation, CPU ms/1k uses a 1,000-review subset, fp32, 12 threads.

| Model | Accuracy [95% CI] | F1 | ROC-AUC | Train time (s) | GPU ms/1k | CPU ms/1k | Size (MB) |
|---|---|---|---|---|---|---|---|
| TF-IDF + Naive Bayes | 0.8593 [0.8551, 0.8635] | 0.8561 | 0.9346 | 8.2 | – | 365 | 3.2 |
| TF-IDF + Logistic Regression | 0.8909 [0.8870, 0.8946] | 0.8909 | 0.9589 | 9.0 | – | 332 | 2.1 |
| TF-IDF + Linear SVM | 0.8914 [0.8874, 0.8950] | 0.8914 | 0.9589 | 9.2 | – | 322 | 2.1 |
| DistilBERT | 0.9274 [0.9242, 0.9305] | 0.9283 | 0.9790 | 203.6 | 1,244 | 75,941 | 256.1 |
| BERT-base | 0.9395 [0.9364, 0.9424] | 0.9402 | 0.9846 | 363.5 | 2,151 | 275,552 | 418.4 |

![Test metrics by model](results/figures/test/01_test_metrics.png)

![F1 vs CPU speed](results/figures/test/05_f1_vs_cpu_speed.png)

- BERT beats the best baseline (Linear SVM) by +4.9 F1 points (95% CI 4.5–5.3; McNemar p < 1e-100) and DistilBERT by +1.2 (0.9–1.4; Holm p = 1.6e-21). Removing the 123 test reviews that also appear in train/val changes accuracy by at most 0.0004.
- Accuracy costs CPU time: about 0.32 s (SVM), 76 s (DistilBERT) and 276 s (BERT) per 1,000 reviews; DistilBERT keeps 1.2 F1 points less than BERT at 28% of its CPU time.
- 72.8% of BERT's 1,513 errors are made with confidence ≥ 0.9; in a 40-error sample (one reader, kinds not rates) the largest groups are mixed sentiment (18), sarcasm/irony (5) and comparison to other works (5), with a "so bad it's good" pattern running through them.
- Occlusion attributions (`src/explain.py`) point to sentiment words a human would also choose, but predictions are so confident that no single word moves `prob_pos` by more than 0.008 in the 6 examples.
- On 28 hand-written sentences (illustrations, not rates) BERT flips 7/8 negation pairs correctly (DistilBERT 5/8, SVM 2/8) but misclassifies all 4 sarcastic reviews, as does DistilBERT. Full findings: `results/test/evaluation_findings.md`.

## Phase 3 — BERT highlights
Notebook: `notebooks/03_bert_finetune.ipynb` (helpers in `src/bert_analysis.py`); figures in `results/figures/bert/`, numbers in `results/bert/bert_summary.json`, write-up in `results/bert/bert_findings.md`. Runs: `python -m src.experiments run` (lr 2e-5, 2 epochs, max length 256, fp16, seed 42; 18.7 GPU minutes in total). Test-set results come in Phase 4.

- Final BERT (`p3_bert_L256_head_tail_lr2e-5_s42`, head + tail truncation) reaches validation accuracy 0.9285 and F1 0.9292 vs 0.8948 / 0.8966 for the best baseline (TF-IDF + Linear SVM): +3.26 F1 points, 32% fewer errors (McNemar p < 0.0001).
- head + tail beats head-only by +0.62 F1 points, but not significantly overall (p = 0.255); the gain sits in reviews above 512 tokens (+4.9 accuracy points, exploratory p = 0.026).
- DistilBERT loses 0.96 accuracy points (F1 0.9196) for 2.0x faster GPU inference, 44% less training time and a 39% smaller model, and still beats the SVM.
- BERT trained on 1,000 reviews (F1 0.8764) is still below the SVM; on 5,000 reviews (F1 0.9176) it is already above it. Validation scores are slightly optimistic for the selected BERT.

![Validation metrics: BERT vs baselines](results/figures/bert/05_val_comparison.png)

