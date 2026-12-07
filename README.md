# DepositPilot: Campaign Targeting Model

`bank_campaign_model.py` ranks bank clients by how likely they are to subscribe to a term deposit, so call-centre agents call the most promising clients first. It compares a baseline, logistic regression, a Random Forest and LightGBM (default and tuned) on the same stratified folds with PR-AUC, chooses each model's threshold from assumed call costs, evaluates the selected model once on a locked test set, explains it with permutation importance and SHAP, checks it by age band and by job, and writes `model_selection_report.md` from the computed values.

This is a guided project on public data. The costs (5 units for a missed subscriber, 1 unit for a wasted call) are teaching assumptions, not figures from a bank.

## Data

- **File:** `bank-full.csv` from the UCI Bank Marketing dataset: https://archive.ics.uci.edu/dataset/222/bank+marketing (45,211 calls, 16 input columns and the outcome `y`, separated by semicolons).
- **Licence:** CC BY 4.0. Credit: Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
- **Where it goes:** the file is included in this repository, unchanged, next to the script, because the licence allows sharing with credit. If it is missing, download the dataset from the page above, unzip it, unzip `bank.zip` inside it, and copy `bank-full.csv` into the project folder next to `bank_campaign_model.py`. The script reads it by its relative name, so no path needs editing.

## Setup

You need Python 3.10 or newer. Open a terminal in the project folder and follow the steps for your system.

### Windows (PowerShell)

```
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

In Command Prompt use `.venv\Scripts\activate` instead. If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again. If LightGBM fails to import, install the Microsoft Visual C++ Redistributable from Microsoft's website.

### macOS

```
brew install libomp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

LightGBM needs the OpenMP library (`libomp`) on macOS.

### Linux (Ubuntu or Debian)

```
sudo apt install python3-venv libgomp1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`.venv` must appear at the start of the terminal line before you run the script. `requirements.txt` lists the libraries (pandas, NumPy, scikit-learn, LightGBM, SHAP, matplotlib) with the versions used for the saved run.

## Run

From the project folder, with `.venv` active:

```
python bank_campaign_model.py
```

The script prints every number used in the report, section by section (1. Data audit to 8. Report), and ends with its run time: about 9 minutes on a 2-core machine, less on most laptops. Every random step uses `random_state=42`, so a second run gives the same numbers; only the fit times change, because they are measured on your machine. The speed clause of the decision rule compares these measured fit times. On a machine that is not busy, the default LightGBM fits about 7 times faster than the tuned one, so the same model is selected on every run. LightGBM uses all processor cores, and heavy programs running at the same time can slow it down many times over, which could change the times and the selection, so run the script on its own. LightGBM 4.7 prints a warning that the `eval_set` argument is deprecated; it is only a warning and does not change the results.

## Output files

Each run rewrites these files in the project folder:

| File | What it contains |
|---|---|
| `model_selection_report.md` | The report for the campaign manager: question, protocol and decision rule, results, decision and single test evaluation, explanations, fairness, segment findings and limitations. Every number is filled in by the script. |
| `model_comparison.csv` | One row per model: PR-AUC and ROC-AUC mean and std over the 5 folds, mean fit time, best threshold, out-of-fold expected cost and the cost at 0.5. |
| `permutation_importance.csv` | Drop in test PR-AUC when each column is shuffled (mean and std of 10 repeats), including the pure-noise column. |
| `shap_bar.png` | Mean absolute SHAP value per column for the selected model (global). |
| `shap_beeswarm.png` | SHAP value of every test client for the top columns, coloured by the column value (global). |
| `shap_waterfall.png` | How each column moves the score of the client the model ranks first (local). |
| `fairness_by_age_band.csv` | For each age band (under 30, 30 to 59, 60 and over): n, confusion counts, base rate, selection rate, TPR, FPR, selection rate divided by base rate and a small-band flag. |
| `segment_errors_by_job.csv` | For each job: n, positive rate, selection rate, error rate with a bootstrap 95% interval, recall, precision and a flag for segments under 100 rows, sorted by error rate. |

## Files in the repository

```
depositpilot/
  bank_campaign_model.py       the whole project, in numbered sections 1 to 8
  bank-full.csv                the raw data, unchanged
  requirements.txt             libraries, with the versions used
  README.md                    this file
  model_selection_report.md    and the CSV and PNG files listed above, from the last run
```
