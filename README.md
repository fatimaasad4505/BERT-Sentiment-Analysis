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

## Results
TBD
