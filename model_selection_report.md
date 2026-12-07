# DepositPilot: Model Selection Report

## Question

Which clients should the agents call first? The model ranks bank clients by how likely they are to subscribe to a term deposit. Data: UCI Bank Marketing (`bank-full.csv`), 45,211 past calls, 11.7% of them a yes.

## Protocol

- **Leakage:** `duration` is the length of the last call, known only after the call has happened, so a model using it cannot help decide whom to call. It was dropped before modelling and the script asserts it is not a feature.

- **Data:** text columns one-hot encoded with 'unknown' kept as its own category (50 features); `pdays` = -1 (never contacted before, 36,954 rows) is kept as a value.

- **Split:** stratified 80/20 (random_state=42): 36,168 development and 9,043 test rows, positive rate 0.117 in both. The test set is used once, for the selected model, and afterwards only for the explanations.

- **Metric:** PR-AUC next to its baseline, the positive rate (0.117); ROC-AUC as a reference. Accuracy is not used: always saying no is already 88.3% accurate and finds nobody. All models share one StratifiedKFold(5, shuffle=True, random_state=42).

- **Candidates:** a same-probability baseline, logistic regression (scaled inside a pipeline), a 300-tree Random Forest and a 300-tree LightGBM (learning rate 0.05), all with balanced class weights, plus a tuned LightGBM (tree count by early stopping, 50 rounds, binary log loss, on a 25% validation split of the development set; five settings by RandomizedSearchCV, 10 combinations, PR-AUC, development set only).

- **Costs (teaching assumptions, not bank figures):** a missed subscriber costs 5 units, a wasted call 1. Each model gets the threshold between 0.05 and 0.95 with the lowest cost on out-of-fold probabilities.

- **Decision rule (written before the results):** The model with the lowest out-of-fold expected cost wins, unless the gap to the runner-up is under 5% and the runner-up trains faster, in which case the faster model is chosen.

## Results

| Model | PR-AUC mean | PR-AUC std | ROC-AUC mean | ROC-AUC std | Fit time (s) |
|---|---|---|---|---|---|
| LightGBM (default) | 0.4429 | 0.0105 | 0.7949 | 0.0024 | 0.4729 |
| LightGBM (tuned) | 0.4271 | 0.0196 | 0.7815 | 0.0041 | 3.1402 |
| Random Forest | 0.4127 | 0.0182 | 0.7806 | 0.0058 | 4.3645 |
| Logistic regression | 0.3981 | 0.0075 | 0.7636 | 0.0032 | 0.0601 |
| Baseline (prior) | 0.1170 | 0.0001 | 0.5000 | 0.0000 | 0.0081 |

The baseline's PR-AUC (0.117) equals the positive rate and its ROC-AUC is 0.500. Before tuning, LightGBM (default) vs Random Forest: PR-AUC gap 0.0302 against a larger fold std of 0.0182, so they are clearly different; per-fold differences [0.0341, 0.0096, 0.027, 0.0389, 0.0412], LightGBM (default) wins 5 of 5 folds. After tuning, LightGBM (default) vs LightGBM (tuned): PR-AUC gap 0.0158 against a larger fold std of 0.0196, so they are not clearly different; per-fold differences [0.026, 0.0048, 0.0142, 0.0273, 0.0068], LightGBM (default) wins 5 of 5 folds.

Early stopping chose 2632 trees, frozen for the search, cross-validation and the final model; best settings {'subsample': 0.8, 'reg_lambda': 10.0, 'num_leaves': 15, 'min_child_samples': 100, 'colsample_bytree': 0.8}. The tuned LightGBM did not beat the default one (0.4271 against 0.4429): the tree count that minimised log loss did not give a better ranking of the clients.

| Model | Best threshold | Expected cost | Expected cost at 0.5 |
|---|---|---|---|
| LightGBM (default) | 0.55 | 12649 | 12817 |
| LightGBM (tuned) | 0.51 | 13104 | 13193 |
| Random Forest | 0.35 | 13287 | 14696 |
| Logistic regression | 0.60 | 14003 | 15248 |
| Baseline (prior) | 0.12 | 21155 | 21155 |

Policies to beat on the development set: contact nobody costs 21,155, contact everyone 31,937.

## Decision

Applying the rule: **LightGBM (default)** is selected at threshold 0.55, because it has the lowest out-of-fold expected cost; the runner-up (LightGBM (tuned)) costs 3.6% more and does not train faster. It was fitted on the whole development set and scored once on the test set:

| Test measure (one evaluation) | Value |
|---|---|
| PR-AUC | 0.4644 |
| Baseline PR-AUC (positive rate) | 0.1170 |
| ROC-AUC | 0.8004 |
| Precision at 0.55 | 0.4138 |
| Recall at 0.55 | 0.5879 |
| Expected cost at 0.55 | 3,061 |
| Precision at 0.50 | 0.3627 |
| Recall at 0.50 | 0.6267 |
| Expected cost at 0.50 | 3,140 |
| Expected cost, contact nobody | 5,290 |
| Expected cost, contact everyone | 7,985 |

At 0.55 the model calls 16.6% of the test clients; 41.4% of those calls end with a yes (against 11.7% when calling at random) and they reach 58.8% of the subscribers, at an expected cost 42.1% below contacting nobody. The test PR-AUC (0.4644) is +0.0215 from the cross-validation mean (0.4429 +/- 0.0105), just outside the range of the fold scores (0.4284 to 0.4534). The final model learns from all development rows, a quarter more than each fold model, and the test set is one sample; the leakage checks hold, and nothing was changed after the test.

## Explanations

Explained model: LightGBM (default). Permutation importance on the test set (10 shuffles), computed after all metrics, with the same model retrained once with a pure-noise column:

| Column | Drop in PR-AUC | Std |
|---|---|---|
| poutcome_success | 0.1402 | 0.0056 |
| day | 0.0671 | 0.0058 |
| contact_unknown | 0.0378 | 0.0034 |
| pdays | 0.0251 | 0.0019 |
| month_jun | 0.0186 | 0.0032 |

The noise column scores 0.0006 +/- 0.0027 (rank 30 of 51). It is not among the 26 columns whose mean drop is more than twice their std, so its effect cannot be told apart from zero, like every column ranked below it. In SHAP it ranks 11 of 51 (mean |SHAP| 0.0757 against 0.2805 for contact_unknown): the trees still split on a random column with many distinct values, so a SHAP rank alone does not prove a column matters.

Top SHAP columns of the selected model: contact_unknown (0.2812), balance (0.1850), day (0.1820), poutcome_success (0.1601), housing_no (0.1582). SHAP values are in log-odds units, not percentage points. Additivity check for the client ranked first: base value + SHAP values = 3.6886, model output = 3.6886. These describe what the model uses, not what makes a client subscribe, and related columns (month and day, `pdays` and `poutcome`) share importance.

## Fairness

Out-of-fold predictions of the development set at threshold 0.55:

| Age band | n | Base rate | Selection rate | TPR | FPR |
|---|---|---|---|---|---|
| under 30 | 4270 | 0.1754 | 0.3143 | 0.6996 | 0.2323 |
| 30 to 59 | 30451 | 0.0983 | 0.1164 | 0.4793 | 0.0768 |
| 60 and over | 1447 | 0.3372 | 0.7084 | 0.9098 | 0.6058 |

Demographic parity difference: 0.5919 | Disparate impact ratio: 0.1643 | Equal opportunity difference: 0.4305

Selection is highest for 60 and over (0.708, base rate 0.337) and lowest for 30 to 59 (0.116, base rate 0.098). Part of the gap follows from the different base rates (base-rate gap 0.239), but the selection-rate gap is larger and selection rate divided by base rate is 60 and over 2.10, under 30 1.79, 30 to 59 1.18. Recall is 0.910 for 60 and over and 0.479 for 30 to 59. The disparate impact ratio is below 0.8: the four-fifths rule raises a warning flag, not a legal verdict. The smallest band (60 and over, 1,447 rows) gives the least precise rates. Hand check for 30 to 59: selection rate (1435 + 2110) / 30451 = 0.1164, TPR 1435 / (1435 + 1559) = 0.4793. No fix was applied: using age, or a threshold per band, is a decision for the bank's compliance team.

## Segment findings

**Exploratory:** found by looking, not tested in advance; leads to check on new data, causes not verified. Same out-of-fold predictions; 95% interval from 1,000 bootstrap resamples of the rows inside each job.

| Job | n | Positive rate | Selection rate | Error rate | CI low | CI high | Recall | Precision | Small (< 100) |
|---|---|---|---|---|---|---|---|---|---|
| student | 758 | 0.289 | 0.586 | 0.365 | 0.328 | 0.398 | 0.881 | 0.435 | False |
| retired | 1812 | 0.230 | 0.450 | 0.289 | 0.269 | 0.310 | 0.851 | 0.434 | False |
| unemployed | 1024 | 0.154 | 0.216 | 0.185 | 0.161 | 0.209 | 0.601 | 0.430 | False |
| management | 7511 | 0.139 | 0.208 | 0.171 | 0.162 | 0.179 | 0.635 | 0.423 | False |
| admin. | 4141 | 0.123 | 0.181 | 0.160 | 0.148 | 0.171 | 0.587 | 0.399 | False |
| unknown | 234 | 0.120 | 0.188 | 0.154 | 0.111 | 0.201 | 0.643 | 0.409 | False |
| self-employed | 1243 | 0.114 | 0.158 | 0.150 | 0.131 | 0.171 | 0.535 | 0.388 | False |
| technician | 6068 | 0.109 | 0.145 | 0.141 | 0.133 | 0.150 | 0.517 | 0.390 | False |
| housemaid | 1013 | 0.084 | 0.113 | 0.121 | 0.102 | 0.141 | 0.447 | 0.333 | False |
| entrepreneur | 1186 | 0.085 | 0.082 | 0.110 | 0.093 | 0.127 | 0.337 | 0.351 | False |
| services | 3348 | 0.089 | 0.091 | 0.104 | 0.093 | 0.114 | 0.430 | 0.420 | False |
| blue-collar | 7830 | 0.073 | 0.062 | 0.093 | 0.087 | 0.100 | 0.287 | 0.340 | False |

Exploratory finding: the error rate is highest for student (0.365, 0.328 to 0.398) and retired (0.289, 0.269 to 0.310), against 0.148 overall and 0.093 for blue-collar. The model calls 58.6% of student and 45.0% of retired clients against 16.3% overall, so more calls may mean more wrong calls; a possible cause, not a verified one. No job has fewer than 100 rows, so none is flagged as small.

## Limitations

- One older phone campaign of one Portuguese bank: behaviour, products and economic conditions may differ today.

- The costs (5 and 1) are teaching assumptions; real costs would change the threshold and maybe the selected model.

- The data is ordered in time (month and day) but the splits are random, so results may be more optimistic than on a later period.

- Balanced class weights push the probabilities up and they are not calibrated, so a score is not a true chance of subscribing.

- The fairness check covers three age bands at one threshold: a basic audit, not a legal or ethical clearance.

- Importance, SHAP and segments describe model behaviour on observational data, not causes, and SHAP gave weight to the noise column.

- Five folds and one test split give a rough idea of uncertainty, and the fit times depend on the machine.

- `poutcome` and `pdays` depend on how earlier contacts were recorded, which may not hold in a real deployment.
