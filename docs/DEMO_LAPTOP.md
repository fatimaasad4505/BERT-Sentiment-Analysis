# Running the demo on the presentation laptop (Windows, no internet needed)

The demo is a local web page (Gradio) that runs five sentiment models on the CPU. After the one-time setup it works fully offline.

## 1. What to bring
- **The code**: it comes from GitHub with `git clone https://github.com/fatimaasad4505/BERT-Sentiment-Analysis.git` (needs internet once).
- **`models\demo\` on a USB drive** (not in git). Total size: **682 MB** (BERT 419 MB, DistilBERT 257 MB, the three TF-IDF models 3-4 MB each). Format the drive exFAT or NTFS (FAT32 cannot hold the BERT file reliably).

  USB layout:
  ```
  <USB>\models\demo\
  ├── bert\         (config.json, demo_config.json, model.safetensors, tokenizer.json, tokenizer_config.json)
  ├── distilbert\   (same five files)
  ├── svm\          (demo_config.json, model.joblib)
  ├── lr\           (demo_config.json, model.joblib)
  └── nb\           (demo_config.json, model.joblib)
  ```
  Target layout in the clone: the same folder at `<repo>\models\demo\`, so that `<repo>\models\demo\bert\model.safetensors` exists.
- The **recorded video** of the demo (fallback).

## 2. One-time setup (needs internet, about 10 minutes)
1. Install **Python 3.12** from https://www.python.org/downloads/ and tick "Install launcher for all users" (this gives the `py` command).
2. Clone the repository and open PowerShell in it:
   ```powershell
   git clone https://github.com/fatimaasad4505/BERT-Sentiment-Analysis.git
   cd BERT-Sentiment-Analysis
   ```
3. Copy the models from the USB drive (replace `E:` with the drive letter):
   ```powershell
   robocopy "E:\models\demo" "$PWD\models\demo" /E
   ```
4. Allow local scripts once:
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
5. Run the setup (creates `.venv-demo`, installs about 1 GB of packages, runs a self-check):
   ```powershell
   .\scripts\setup_demo.ps1
   ```
   It ends with a table and `ALL CHECKS PASSED`. That line proves this laptop gives the same predictions as the build PC.

**Before you leave home:** run `.\.venv-demo\Scripts\python.exe scripts\check_demo.py` on the presentation laptop (all rows must be PASS) and keep the recorded video on the laptop and on the USB drive.

## 3. Start the demo
```powershell
.\scripts\run_demo.ps1
```
The browser opens at http://127.0.0.1:7860 after about 20-60 seconds (the models load first). If Windows Firewall asks, allow **Private networks** only; the app listens on this laptop only.

## 4. A 2-minute demo script
1. **Positive example** → keep BERT selected → *Predict*. Point at the confidence bars.
2. *Explain words*: green words pushed towards Positive, red towards Negative; darker = stronger.
3. **Negation example** → *Compare all models*: BERT gets it right, the other four models get it wrong (the agreement sentence says who disagrees).
4. **Sarcasm example** (known failure) → *Predict*: BERT is confidently wrong. The words are positive, the meaning is negative.
5. **Long review** → *Predict*: read the truncation note (BERT reads only part), then *Compare all models*.
6. Tab **How we preprocess text**: keep *TF-IDF models* and the default review, click the buttons **1 → 11** (each unlocks the next): `<br />` disappears, "WASN'T" becomes "was not", stop words turn red but the negations stay green, and step 11 shows exactly why Logistic Regression says Positive or Negative. Then switch to *BERT / DistilBERT*, pick the **Long review** example and click steps **3 and 4**: the grey tokens in the middle are cut off (first 64 + last 190 are kept). *Show all steps* shows the whole chain at once.

## 5. Presentation-day checklist
- [ ] Charger plugged in; power plan **High performance**; sleep and screen-off set to Never.
- [ ] Notifications off (Focus assist / Do not disturb); close heavy apps (browsers with many tabs, Teams, Zoom).
- [ ] Start the app **10 minutes early** and click every example once (the first call is slower).
- [ ] Open the notebooks and figures you want to show.
- [ ] Fallback order if something breaks: local app → recorded video (copy it to the laptop desktop).

## 6. Troubleshooting
| Problem | Fix |
|---|---|
| "running scripts is disabled" | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or start with `powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1` |
| Port already in use | `.\scripts\run_demo.ps1 -Port 7861` |
| "Missing model folders" | Copy `models\demo\<name>` from the USB drive; all 5 folders are needed |
| Error about the scikit-learn version | Run `.\scripts\setup_demo.ps1` again. Never run `pip install -U scikit-learn`. |
| "Python 3.12 was not found" | Install Python 3.12 from python.org with the launcher |
| Explanations are slow | Use DistilBERT or a TF-IDF model for *Explain words* |
| `check_demo` shows FAIL | Read the FAIL row: it names the model and the file or example that differs |
