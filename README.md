# BERT Sentiment Analysis on IMDb

This project classifies IMDb movie reviews as positive or negative. It compares three classical TF-IDF models (Naive Bayes, Logistic Regression, Linear SVM) with fine-tuned BERT (`bert-base-uncased`) and DistilBERT, using the Hugging Face dataset `stanfordnlp/imdb`. Everything was built on Windows with one NVIDIA RTX 3070 (8 GB); a local Gradio app lets you try all five models on any review.

## Headline results

Scored once on the 25,000-review test set (intervals: paired bootstrap, 1,000 resamples; source: `results/test/test_metrics.csv`, `results/test/efficiency.csv`).

| Model | Accuracy [95% CI] | F1 | ROC-AUC | CPU ms per 1k reviews | Size (MB) |
|---|---|---|---|---|---|
| TF-IDF + Naive Bayes | 0.8593 [0.8551, 0.8635] | 0.8561 | 0.9346 | 365 | 3.2 |
| TF-IDF + Logistic Regression | 0.8909 [0.8870, 0.8946] | 0.8909 | 0.9589 | 332 | 2.1 |
| TF-IDF + Linear SVM | 0.8914 [0.8874, 0.8950] | 0.8914 | 0.9589 | 322 | 2.1 |
| DistilBERT | 0.9274 [0.9242, 0.9305] | 0.9283 | 0.9790 | 75,941 | 256.1 |
| BERT-base | **0.9395** [0.9364, 0.9424] | **0.9402** | **0.9846** | 275,552 | 418.4 |

BERT beats the best baseline (Linear SVM) by 4.88 F1 points (95% CI 4.47 to 5.29); the exact McNemar test gives p = 8.1e-126 (Holm-adjusted 1.6e-125, `results/test/significance.csv`). CPU speed was measured in fp32 with 12 threads on a 1,000-review subset.

![Test metrics by model](results/figures/test/01_test_metrics.png)

![F1 vs CPU speed](results/figures/test/05_f1_vs_cpu_speed.png)

## Dataset and preparation

`stanfordnlp/imdb` has 25,000 training and 25,000 test reviews (balanced; the "unsupervised" split is ignored). The 98 duplicate training reviews were dropped (no duplicate pair had conflicting labels). A stratified 10% of the cleaned training set became the validation set (seed 42). Final sizes (`results/data_split_manifest.json`):

| Split | Reviews | Negative | Positive |
|---|---|---|---|
| Train | 22,411 | 11,188 | 11,223 |
| Validation | 2,491 | 1,243 | 1,248 |
| Test | 25,000 | 12,500 | 12,500 |

The test set is never filtered. It contains 201 duplicate rows and 123 reviews that also appear in train/val; they were kept, and removing the 123 changes any model's accuracy by at most 0.0004 (`results/test/overlap_sensitivity.csv`). The test set was used exactly once, in Phase 4, after the protocol (`results/test/protocol.md`) was committed and a validation reproduction gate passed. Nothing was changed after seeing test results.

## Method in brief

- **Phase 1, EDA and cleaning** ([notebooks/01_eda.ipynb](notebooks/01_eda.ipynb)). Explores class balance, noise (`<br />` tags), review length and informative words. BERT text is only lightly cleaned (HTML breaks and whitespace; no lowercasing, no stop-word removal). Classical text is lowercased, contractions are expanded, and stop words are removed except negations.
- **Phase 2, classical baselines** ([notebooks/02_baselines.ipynb](notebooks/02_baselines.ipynb)). TF-IDF (50k features) with Naive Bayes, Logistic Regression and Linear SVM. Hyperparameters were chosen by 5-fold cross-validation on train only (F1); validation was only used to report the final models.
- **Phase 3, BERT fine-tuning** ([notebooks/03_bert_finetune.ipynb](notebooks/03_bert_finetune.ipynb)). BERT and DistilBERT, max length 256, learning rate 2e-5, 2 epochs, batch 16, fp16, seed 42. Two truncation strategies were compared on validation F1: first 254 tokens (`head`) and first 64 + last 190 tokens (`head_tail`, selected). Two extra runs on 1,000 and 5,000 training reviews give a small learning curve. Total GPU training time: 18.7 minutes.
- **Phase 4, test evaluation, error analysis, explainability, robustness** ([notebooks/04_evaluation.ipynb](notebooks/04_evaluation.ipynb)). One scoring run on the test set (`src/test_eval.py`), then accuracy/F1 with bootstrap intervals, McNemar and paired-bootstrap tests, accuracy by review length, a tagged sample of 40 BERT errors, word-deletion (occlusion) attributions for 6 reviews, and 28 hand-written robustness sentences (negation pairs, sarcasm, other domains).
- **Phase 5, demo** (code in `app/` and `src/demo_*.py`; guide in [docs/DEMO_LAPTOP.md](docs/DEMO_LAPTOP.md)). A Gradio app runs the five models on CPU, explains predictions by word highlights, compares all models on one review, and has a tab that walks through the preprocessing steps of the TF-IDF and BERT pipelines.

## Key findings

- BERT gains 4.88 F1 points over the Linear SVM (0.9402 vs 0.8914) and 1.19 points over DistilBERT (CI 0.93 to 1.44); all differences are significant after Holm correction.
- The accuracy costs CPU time: about 0.32 s (SVM), 75.9 s (DistilBERT) and 275.6 s (BERT) per 1,000 reviews. DistilBERT is 3.6 times faster than BERT on CPU and 1.2 F1 points worse.
- Long reviews are harder: BERT's error rate is 7.0% above 256 tokens vs 5.4% at or below 256, and 40.1% of test reviews are above 256 tokens. On validation, `head_tail` truncation beat `head` by 0.62 F1 points overall (not significant, p = 0.255), with the gain in reviews above 512 tokens (+4.9 accuracy points, exploratory p = 0.026).
- BERT is confident when it is wrong: 72.8% of its 1,513 test errors (911 false positives, 602 false negatives) have a probability of at least 0.9.
- In a 40-error sample (one reader; kinds, not rates) the largest groups are mixed sentiment (18), sarcasm or irony (5) and comparison to other works (5).
- On 28 hand-written sentences (illustrations, not rates) BERT flips 7 of 8 negation pairs correctly, DistilBERT 5 of 8 and the SVM 2 of 8; BERT gets 0 of 4 sarcastic reviews right.
- Data efficiency: BERT trained on 1,000 reviews (validation F1 0.8764) is still below the SVM (0.8966); with 5,000 reviews it is above (0.9176); the full train set gives 0.9292.
- Validation and test agree on the ranking: the baselines lost 0.4 to 2.1 F1 points from validation to test (Naive Bayes the most), BERT gained 1.1 and DistilBERT 0.9; the test set was scored only once, so no choice depends on it.

## Run the demo on another Windows PC

The code comes from GitHub; the five model folders (682 MB, not in git) come from a USB drive.

1. Install **Python 3.12** from https://www.python.org/downloads/ and tick "Install launcher for all users" (this gives the `py` command).
2. Clone the repository:
   ```powershell
   git clone https://github.com/fatimaasad4505/BERT-Sentiment-Analysis.git
   cd BERT-Sentiment-Analysis
   ```
3. Copy the `models\demo` folder from the USB drive into the repository, so that `models\demo\bert\model.safetensors` exists:
   ```powershell
   robocopy "E:\models\demo" "$PWD\models\demo" /E
   ```
   (replace `E:` with the USB drive letter). The result must look like this:
   ```
   BERT-Sentiment-Analysis\models\demo\
   ├── bert\         (config.json, demo_config.json, model.safetensors, tokenizer.json, tokenizer_config.json)
   ├── distilbert\   (same five files)
   ├── svm\          (demo_config.json, model.joblib)
   ├── lr\           (demo_config.json, model.joblib)
   └── nb\           (demo_config.json, model.joblib)
   ```
4. Allow local PowerShell scripts once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
5. Run the setup (internet needed once, about 1 GB of packages). It creates `.venv-demo`, installs the pinned CPU packages and ends with `ALL CHECKS PASSED`:
   ```powershell
   .\scripts\setup_demo.ps1
   ```
6. Start the app (works offline) and open http://127.0.0.1:7860:
   ```powershell
   .\scripts\run_demo.ps1
   ```

Checklist, a 2-minute demo script and troubleshooting: [docs/DEMO_LAPTOP.md](docs/DEMO_LAPTOP.md).

## Reproduce the training (optional, needs an NVIDIA GPU)

Python 3.12, a CUDA-capable GPU (developed on an RTX 3070, 8 GB), PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1                                  # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.data                        # Phase 1: build data/processed/*.parquet (add --force to rebuild)
.\.venv\Scripts\python.exe -m pytest -q -m "not slow"         # fast tests
.\.venv\Scripts\python.exe -m src.baselines --force *> data\logs\baselines_full.log        # Phase 2
.\.venv\Scripts\python.exe -m src.train --benchmark           # Phase 3: speed benchmark
.\.venv\Scripts\python.exe -m src.experiments run *> data\logs\phase3_run.log              # Phase 3: the 5 runs
.\.venv\Scripts\python.exe -m src.experiments status
.\.venv\Scripts\python.exe -m src.test_eval --check-val       # Phase 4: validation reproduction gate
.\.venv\Scripts\python.exe -m src.explain *> data\logs\phase4c_explain.log                 # Phase 4C: attributions, robustness
```

`data\logs` must exist before the redirected commands. The notebooks are executed with `.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=bert-imdb notebooks\<name>.ipynb`.

The one test run, `python -m src.test_eval`, is already done: `results/test/TEST_EVAL_DONE.json` is committed and the script refuses to run again unless `--force` is passed. Do not re-score the test set to tune anything.

## Repository structure

```
.
├── README.md, CLAUDE.md        this file; project rules and phase log
├── requirements.txt            training environment (pinned, CUDA build of torch)
├── requirements-demo.txt       demo environment (pinned, CPU-only)
├── pyproject.toml              ruff and pytest settings
├── app/                        app.py (Gradio UI), examples.json
├── docs/                       DEMO_LAPTOP.md (laptop guide)
├── notebooks/                  01_eda ... 04_evaluation (.py jupytext source + executed .ipynb)
├── scripts/                    setup_demo.ps1, run_demo.ps1, check_demo.py, build_examples.py
├── src/                        all logic: data, baselines, bert_data, train, experiments,
│                               test_eval, inference, explain, robustness, error_analysis,
│                               demo_*.py, preprocess_steps.py, export_demo.py
├── tests/                      pytest suite (one test file per module)
├── results/                    committed results: baselines/, bert/, test/, explain/, demo/,
│                               eda/, figures/, data_split_manifest.json, experiments_log.csv
├── reports/                    (empty, reserved)
├── data/                       NOT in git: processed splits, logs, checkpoints
└── models/                     NOT in git: trained models (bert/, baselines/, demo/)
```

## Limitations

- Maximum input length is 256 tokens (40% of test reviews are longer); no other length was tried.
- One random seed (42) and one learning rate (2e-5); there was no hyperparameter sweep for the transformers because of the GPU time budget. Differences of a few tenths of an F1 point between BERT variants are not reliable.
- Sarcasm, irony and mixed reviews remain hard; BERT is often confident when wrong.
- English movie reviews only; the 8 out-of-domain sentences (products, restaurants) are an illustration, not a test of transfer.
- The robustness results come from 28 hand-written sentences and the error categories from a sample of 40 errors tagged by one reader; both are illustrations, not rates.
- Occlusion (word deletion) shows what one model does on one input; it is unreliable when words interact (for example "not ... good").

## References

- Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. ACL 2011. (IMDb dataset)
- Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019.
- Sanh, V., Debut, L., Chaumond, J., Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108.
- Monroe, B. L., Colaresi, M. P., Quinn, K. M. (2008). Fightin' Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political Conflict. Political Analysis 16(4). (weighted log-odds)
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12.
- Wolf, T. et al. (2020). Transformers: State-of-the-Art Natural Language Processing. EMNLP 2020 (System Demonstrations). (Hugging Face Transformers; the base models and the dataset were downloaded from the Hugging Face Hub)
- Abid, A. et al. (2019). Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild. arXiv:1906.02569.
