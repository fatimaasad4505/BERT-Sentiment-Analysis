# Running the demo on the presentation laptop (Windows, no internet needed)

The demo is a local web page (Gradio) that runs five sentiment models on the CPU. After the one-time setup it works fully offline.

## 1. What to bring
- **The repo**: `git clone` it, or copy a zip of the project folder.
- **`models\demo\` with all 5 folders** (`bert`, `distilbert`, `svm`, `lr`, `nb`) on a USB drive. They are not in git. Total size: **about 682 MB** (BERT 419 MB, DistilBERT 257 MB, the three TF-IDF models about 10 MB). Format the drive exFAT or NTFS (FAT32 cannot hold the BERT file reliably).
- The **recorded video** of the demo (backup).
- HF Space: added in Session 5D

## 2. One-time setup (needs internet, about 10 minutes)
1. Install **Python 3.12** from https://www.python.org/downloads/ and tick "Install launcher for all users" (this gives the `py` command).
2. Open PowerShell in the project folder and allow local scripts once:
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
3. Copy the 5 folders from the USB drive into `models\demo\` inside the project.
4. Run the setup (creates `.venv-demo`, installs packages, runs a self-check):
   ```powershell
   .\scripts\setup_demo.ps1
   ```
   It ends with a table and `ALL CHECKS PASSED`. That line proves this laptop gives the same predictions as the build PC.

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
- [ ] Wake the HF Space 10 minutes early (free Spaces sleep after inactivity).
- [ ] Recorded video ready on the desktop.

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
