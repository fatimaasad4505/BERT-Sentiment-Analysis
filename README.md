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

### BERT (validation set)
Fine-tuned with `python -m src.experiments run` (lr 2e-5, 2 epochs, max length 256, fp16, seed 42); the truncation strategy was chosen on validation F1 only. Artefacts in `results/bert/`. Test-set results come in Phase 4.

| Model | Truncation | Train reviews | Val accuracy | Val F1 | Val ROC-AUC | Train time (min) |
|---|---|---|---|---|---|---|
| BERT-base | head (first 254 tokens) | 22,411 | 0.9225 | 0.9230 | 0.9741 | 5.6 |
| **BERT-base** | **head + tail (64 + 190)** | 22,411 | **0.9285** | **0.9292** | **0.9789** | 6.1 |
| DistilBERT | head + tail | 22,411 | 0.9189 | 0.9196 | 0.9716 | 3.4 |
| BERT-base (learning curve) | head + tail | 1,000 | 0.8760 | 0.8764 | 0.9465 | 1.5 |
| BERT-base (learning curve) | head + tail | 5,000 | 0.9161 | 0.9176 | 0.9673 | 2.2 |

For reference, the best classical baseline (TF-IDF + Linear SVM) reaches 0.8948 accuracy / 0.8966 F1 on validation.

