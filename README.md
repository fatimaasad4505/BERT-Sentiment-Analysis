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

## Results
TBD
