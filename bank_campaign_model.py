import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
import sklearn
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
COST_FN = 5  # a missed subscriber, teaching assumption
COST_FP = 1  # a wasted call, teaching assumption
MIN_N = 100  # segments smaller than this are flagged as small
DATA_FILE = 'bank-full.csv'
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
DECISION_RULE = ('The model with the lowest out-of-fold expected cost wins, unless the gap to the runner-up is '
                 'under 5% and the runner-up trains faster, in which case the faster model is chosen.')

# the SHAP beeswarm places its points with NumPy's global generator, so it is seeded too
np.random.seed(RANDOM_STATE)
start = time.time()


def expected_cost(y_true, proba, threshold):
    call = np.asarray(proba) >= threshold
    y_true = np.asarray(y_true)
    fn = int((~call & (y_true == 1)).sum())
    fp = int((call & (y_true == 0)).sum())
    return COST_FN * fn + COST_FP * fp


def score(model):
    return cross_validate(model, X_dev, y_dev, cv=cv, scoring={'pr_auc': 'average_precision', 'roc_auc': 'roc_auc'})


def summarise(name, s):
    return {'model': name, 'pr_auc_mean': s['test_pr_auc'].mean(), 'pr_auc_std': s['test_pr_auc'].std(),
            'roc_auc_mean': s['test_roc_auc'].mean(), 'roc_auc_std': s['test_roc_auc'].std(),
            'fit_time_s': s['fit_time'].mean()}


def compare_top_two(table):
    first, second = table.iloc[0], table.iloc[1]
    diffs = fold_pr[first['model']] - fold_pr[second['model']]
    wins = int((diffs > 0).sum())
    gap = first['pr_auc_mean'] - second['pr_auc_mean']
    larger_std = max(first['pr_auc_std'], second['pr_auc_std'])
    verdict = 'not clearly different' if gap < larger_std else 'clearly different'
    text = (f"{first['model']} vs {second['model']}: PR-AUC gap {gap:.4f} against a larger fold std of "
            f"{larger_std:.4f}, so they are {verdict}; per-fold differences {np.round(diffs, 4).tolist()}, "
            f"{first['model']} wins {wins} of {len(diffs)} folds")
    print(text)
    return text


def bootstrap_ci(errors, n_boot=1000):
    rng = np.random.default_rng(RANDOM_STATE)
    errors = np.asarray(errors)
    idx = rng.integers(0, len(errors), size=(n_boot, len(errors)))
    rates = errors[idx].mean(axis=1)
    return np.percentile(rates, 2.5), np.percentile(rates, 97.5)


def save_plot(path, title):
    fig = plt.gcf()
    fig.suptitle(title)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('Saved', path)


def md_table(frame, digits=3):
    cells = [[f'{v:.{digits}f}' if isinstance(v, (float, np.floating)) else str(v) for v in row]
             for row in frame.itertuples(index=False)]
    lines = ['| ' + ' | '.join(frame.columns) + ' |', '|' + '---|' * len(frame.columns)]
    return '\n'.join(lines + ['| ' + ' | '.join(row) + ' |' for row in cells])


print(f'scikit-learn {sklearn.__version__} | lightgbm {lgb.__version__} | shap {shap.__version__} | '
      f'pandas {pd.__version__} | numpy {np.__version__}')

# 1. Data audit
print('\n=== 1. Data audit ===')
df = pd.read_csv(DATA_FILE, sep=';')
print('Shape:', df.shape)
print('Column types:')
print(df.dtypes.to_string())
print(f"Share of y = 'yes': {(df['y'] == 'yes').mean():.4f} | accuracy of always saying no: "
      f"{(df['y'] == 'no').mean():.4f}")
df['y'] = df['y'].map({'no': 0, 'yes': 1})
assert df['y'].notna().all()
text_cols = df.select_dtypes(exclude='number').columns
unknown = (df[text_cols] == 'unknown').sum()
print("Count of 'unknown' per column:", unknown[unknown > 0].to_dict())
print('pdays = -1 (never contacted before):', int((df['pdays'] == -1).sum()))
print('Missing cells:', int(df.isna().sum().sum()))

# duration is the length of the call, known only after the call, so it cannot be used to decide whom to call
X = pd.get_dummies(df.drop(columns=['y', 'duration']), columns=list(text_cols), dtype=int)
y = df['y']
assert 'duration' not in X.columns, 'duration leaks the outcome'
print("Categorical columns one-hot encoded with 'unknown' kept as its own category")
print('Final feature count:', X.shape[1])

# 2. Split: the test part stays locked until the single evaluation in section 5
print('\n=== 2. Split ===')
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print(f'Development rows: {len(X_dev)} | test rows: {len(X_test)}')
print(f'Positive rate, full: {y.mean():.4f} | development: {y_dev.mean():.4f} | test: {y_test.mean():.4f}')
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# 3. Compare candidates on the same folds, PR-AUC first
print('\n=== 3. Compare candidates ===')
candidates = {
    'Baseline (prior)': DummyClassifier(strategy='prior'),
    'Logistic regression': Pipeline([('scale', StandardScaler()),
                                     ('model', LogisticRegression(class_weight='balanced', max_iter=1000,
                                                                  random_state=RANDOM_STATE))]),
    'Random Forest': RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=RANDOM_STATE,
                                            n_jobs=-1),
    'LightGBM (default)': LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight='balanced',
                                         random_state=RANDOM_STATE, verbose=-1),
}
fold_pr, rows = {}, []
for name, model in candidates.items():
    s = score(model)
    fold_pr[name] = s['test_pr_auc']
    rows.append(summarise(name, s))
table = pd.DataFrame(rows).sort_values('pr_auc_mean', ascending=False).reset_index(drop=True)
print(table.round(4).to_string(index=False))
base = table.set_index('model').loc['Baseline (prior)']
print(f"Baseline check: PR-AUC {base['pr_auc_mean']:.4f} vs development positive rate {y_dev.mean():.4f} | "
      f"ROC-AUC {base['roc_auc_mean']:.4f} vs 0.5")
top_two_before = compare_top_two(table)

# 4. Tune LightGBM: tree count by early stopping, then RandomizedSearchCV, all on development rows
print('\n=== 4. Tune LightGBM ===')
X_tr, X_val, y_tr, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=RANDOM_STATE)
print(f'Early-stopping split from development: train {len(X_tr)} rows, validation {len(X_val)} rows')
# a generous cap: with balanced class weights the validation logloss keeps improving for a long time
MAX_TREES = 5000
es_model = LGBMClassifier(n_estimators=MAX_TREES, learning_rate=0.05, class_weight='balanced',
                          random_state=RANDOM_STATE, verbose=-1)
es_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric='binary_logloss',
             callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
BEST_ITER = es_model.best_iteration_
print(f'Best iteration on the validation split: {BEST_ITER} of {MAX_TREES}')
assert BEST_ITER < MAX_TREES, 'early stopping never triggered'
print(f'Tree count frozen at {BEST_ITER} for the search, cross-validation and the final model')

param_space = {
    'num_leaves': [15, 31, 63, 127],
    'min_child_samples': [10, 20, 50, 100],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'subsample': [0.6, 0.8, 1.0],
    'reg_lambda': [0.0, 1.0, 5.0, 10.0],
}
fixed = {'n_estimators': BEST_ITER, 'learning_rate': 0.05, 'class_weight': 'balanced', 'subsample_freq': 1,
         'random_state': RANDOM_STATE, 'verbose': -1}
search = RandomizedSearchCV(LGBMClassifier(**fixed), param_space, n_iter=10, scoring='average_precision', cv=cv,
                            random_state=RANDOM_STATE)
search.fit(X_dev, y_dev)
print('Best parameters:', search.best_params_)
print(f'Best search PR-AUC: {search.best_score_:.4f}')

candidates['LightGBM (tuned)'] = LGBMClassifier(**fixed, **search.best_params_)
s = score(candidates['LightGBM (tuned)'])
fold_pr['LightGBM (tuned)'] = s['test_pr_auc']
rows.append(summarise('LightGBM (tuned)', s))
table = pd.DataFrame(rows).sort_values('pr_auc_mean', ascending=False).reset_index(drop=True)
print(table.round(4).to_string(index=False))
top_two = compare_top_two(table)

# 5. Thresholds on out-of-fold probabilities, decision rule, single test evaluation
print('\n=== 5. Thresholds, decision rule and single test ===')
cost_nobody = COST_FN * int(y_dev.sum())
cost_everyone = COST_FP * int((y_dev == 0).sum())
print(f'Development costs of the naive policies: contact nobody {cost_nobody} | contact everyone {cost_everyone}')
oof, cost_rows = {}, []
for name, model in candidates.items():
    oof[name] = cross_val_predict(model, X_dev, y_dev, cv=cv, method='predict_proba')[:, 1]
    costs = [expected_cost(y_dev, oof[name], t) for t in THRESHOLDS]
    best = int(np.argmin(costs))
    cost_rows.append({'model': name, 'best_threshold': THRESHOLDS[best], 'oof_cost': costs[best],
                      'oof_cost_at_0.5': expected_cost(y_dev, oof[name], 0.5)})
table = table.merge(pd.DataFrame(cost_rows), on='model').sort_values('oof_cost').reset_index(drop=True)
print(table[['model', 'best_threshold', 'oof_cost', 'oof_cost_at_0.5', 'fit_time_s']].round(4).to_string(index=False))
table.to_csv('model_comparison.csv', index=False)
print('Saved model_comparison.csv')

print('Decision rule (written before the results):', DECISION_RULE)
best_row, runner_row = table.iloc[0], table.iloc[1]
cost_gap = (runner_row['oof_cost'] - best_row['oof_cost']) / best_row['oof_cost']
runner_faster = runner_row['fit_time_s'] < best_row['fit_time_s']
if cost_gap < 0.05 and runner_faster:
    SELECTED = runner_row['model']
    reason = f"the runner-up costs only {cost_gap:.1%} more and trains faster, so the speed clause applies"
else:
    SELECTED = best_row['model']
    reason = (f"it has the lowest out-of-fold expected cost; the runner-up ({runner_row['model']}) costs "
              f"{cost_gap:.1%} more" + (' and trains faster' if runner_faster else ' and does not train faster'))
THRESHOLD = float(table.set_index('model').loc[SELECTED, 'best_threshold'])
print(f"Best: {best_row['model']} | runner-up: {runner_row['model']} | cost gap {cost_gap:.1%} | "
      f"runner-up faster: {runner_faster}")
print(f'Selected model: {SELECTED} ({reason}) | threshold {THRESHOLD:.2f}')

print('\n' + '=' * 20, 'SINGLE TEST EVALUATION (run once, nothing is changed after it)', '=' * 20)
final_model = clone(candidates[SELECTED]).fit(X_dev, y_dev)
test_proba = final_model.predict_proba(X_test)[:, 1]
test = {'PR-AUC': average_precision_score(y_test, test_proba), 'Baseline PR-AUC (positive rate)': y_test.mean(),
        'ROC-AUC': roc_auc_score(y_test, test_proba)}
for t in [THRESHOLD, 0.5]:
    pred = (test_proba >= t).astype(int)
    test[f'Precision at {t:.2f}'] = precision_score(y_test, pred, zero_division=0)
    test[f'Recall at {t:.2f}'] = recall_score(y_test, pred)
    test[f'Expected cost at {t:.2f}'] = expected_cost(y_test, test_proba, t)
test['Expected cost, contact nobody'] = COST_FN * int(y_test.sum())
test['Expected cost, contact everyone'] = COST_FP * int((y_test == 0).sum())
for k, v in test.items():
    print(f'{k:36}: {v:.4f}' if isinstance(v, float) else f'{k:36}: {v}')
cv_row = table.set_index('model').loc[SELECTED]
print(f"PR-AUC cross-validation {cv_row['pr_auc_mean']:.4f} +/- {cv_row['pr_auc_std']:.4f} | test {test['PR-AUC']:.4f} | "
      f"difference {test['PR-AUC'] - cv_row['pr_auc_mean']:+.4f}")
print(f"Per-fold PR-AUC of {SELECTED}: {np.round(fold_pr[SELECTED], 4).tolist()}")
called = (test_proba >= THRESHOLD).mean()
saving = 1 - test[f'Expected cost at {THRESHOLD:.2f}'] / test['Expected cost, contact nobody']
print(f'At {THRESHOLD:.2f} the model calls {called:.1%} of test clients; its cost is {saving:.1%} below contacting nobody')

# 6. Explain on the test set, after every metric above is recorded
print('\n=== 6. Explain ===')
if hasattr(final_model, 'feature_importances_'):
    explained_name, explained = SELECTED, final_model
else:
    explained_name = 'LightGBM (tuned)'
    explained = clone(candidates[explained_name]).fit(X_dev, y_dev)
print('Explained model:', explained_name)

# sanity check: the same model retrained once with a pure-noise column, which should land near the bottom
rng = np.random.default_rng(RANDOM_STATE)
X_dev_noise = X_dev.assign(noise=rng.normal(size=len(X_dev)))
X_test_noise = X_test.assign(noise=rng.normal(size=len(X_test)))
noise_model = clone(explained).fit(X_dev_noise, y_dev)
perm = permutation_importance(noise_model, X_test_noise, y_test, n_repeats=10, scoring='average_precision',
                              random_state=RANDOM_STATE)
perm_table = pd.DataFrame({'feature': X_test_noise.columns, 'importance_mean': perm.importances_mean,
                           'importance_std': perm.importances_std}).sort_values('importance_mean', ascending=False)
perm_table = perm_table.reset_index(drop=True)
perm_table.to_csv('permutation_importance.csv', index=False)
noise_rank = int(perm_table.index[perm_table['feature'] == 'noise'][0]) + 1
print('Top 10 permutation importance (drop in PR-AUC, test set, model with the noise column):')
print(perm_table.head(10).round(4).to_string(index=False))
print(f'Noise column rank in permutation importance: {noise_rank} of {len(perm_table)}')
noise_row = perm_table.loc[noise_rank - 1]
clear = perm_table[perm_table['importance_mean'] > 2 * perm_table['importance_std']]
print(f"Noise importance: {noise_row['importance_mean']:.4f} +/- {noise_row['importance_std']:.4f} | "
      f"columns whose mean drop is more than twice its std: {len(clear)}, noise among them: {'noise' in set(clear['feature'])}")
print('Saved permutation_importance.csv')

if isinstance(explained, LGBMClassifier):
    X_shap, units = X_test, 'log-odds'
else:
    X_shap, units = X_test.sample(2000, random_state=RANDOM_STATE), 'probability'
sv = shap.TreeExplainer(explained)(X_shap)
if sv.values.ndim == 3:
    sv = sv[:, :, 1]
print('SHAP values shape:', sv.values.shape, '| units:', units)
mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=X_shap.columns).sort_values(ascending=False)
print('Top 5 mean |SHAP|:')
print(mean_abs.head(5).round(4).to_string())
noise_sv = shap.TreeExplainer(noise_model)(X_test_noise.loc[X_shap.index])
if noise_sv.values.ndim == 3:
    noise_sv = noise_sv[:, :, 1]
noise_abs = pd.Series(np.abs(noise_sv.values).mean(axis=0), index=X_test_noise.columns).sort_values(ascending=False)
shap_noise_rank = list(noise_abs.index).index('noise') + 1
print(f'Noise column rank in SHAP (model with the noise column): {shap_noise_rank} of {len(noise_abs)} | '
      f"mean |SHAP| {noise_abs['noise']:.4f} vs top column {noise_abs.index[0]} {noise_abs.iloc[0]:.4f}")

shap.plots.bar(sv, max_display=15, show=False)
save_plot('shap_bar.png', f'{explained_name}: mean |SHAP value| on the test set ({units})')
shap.plots.beeswarm(sv, max_display=15, show=False)
save_plot('shap_beeswarm.png', f'{explained_name}: SHAP values on the test set ({units})')
shap_proba = explained.predict_proba(X_shap)[:, 1]
client = int(np.argmax(shap_proba))
print(f'Waterfall client: test row {client} (the client the model ranks first, probability {shap_proba[client]:.4f})')
shap.plots.waterfall(sv[client], max_display=12, show=False)
save_plot('shap_waterfall.png', f'{explained_name}: why this client is ranked first ({units})')

rebuilt = sv.base_values[client] + sv.values[client].sum()
if units == 'log-odds':
    own = explained.predict(X_shap.iloc[[client]], raw_score=True)[0]
else:
    own = explained.predict_proba(X_shap.iloc[[client]])[0, 1]
print(f'Additivity check: base value + sum of SHAP values = {rebuilt:.4f} | model output = {own:.4f} | '
      f'match: {np.isclose(rebuilt, own, atol=1e-4)}')
print(f'SHAP values are in {units} units for this {explained_name} model, not percentage points')

# 7. Fairness by age band and errors by job, on out-of-fold predictions of the development set
print('\n=== 7. Fairness and segments ===')
pred_oof = (oof[SELECTED] >= THRESHOLD).astype(int)
band = pd.cut(X_dev['age'], bins=[0, 30, 60, 200], labels=['under 30', '30 to 59', '60 and over'], right=False)
fair = pd.DataFrame({'band': band, 'y': y_dev, 'pred': pred_oof})
fair_rows = []
for name, g in fair.groupby('band', observed=True):
    tp = int(((g['pred'] == 1) & (g['y'] == 1)).sum())
    fp = int(((g['pred'] == 1) & (g['y'] == 0)).sum())
    fn = int(((g['pred'] == 0) & (g['y'] == 1)).sum())
    tn = int(((g['pred'] == 0) & (g['y'] == 0)).sum())
    n = len(g)
    fair_rows.append({'age_band': name, 'n': n, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'base_rate': (tp + fn) / n,
                      'selection_rate': (tp + fp) / n, 'tpr': tp / (tp + fn), 'fpr': fp / (fp + tn),
                      'small_band': n < MIN_N})
fairness = pd.DataFrame(fair_rows)
print(fairness.round(4).to_string(index=False))
gaps = {'Demographic parity difference': fairness['selection_rate'].max() - fairness['selection_rate'].min(),
        'Disparate impact ratio': fairness['selection_rate'].min() / fairness['selection_rate'].max(),
        'Equal opportunity difference': fairness['tpr'].max() - fairness['tpr'].min()}
for k, v in gaps.items():
    print(f'{k}: {v:.4f}')
print(f"Base-rate gap between bands (for comparison): {fairness['base_rate'].max() - fairness['base_rate'].min():.4f}")
fairness['selection_to_base'] = fairness['selection_rate'] / fairness['base_rate']
print('Selection rate divided by base rate:', dict(zip(fairness['age_band'], fairness['selection_to_base'].round(2))))
four_fifths = gaps['Disparate impact ratio'] < 0.8
print('Four-fifths rule warning flag (ratio below 0.8):', four_fifths)
mid = fairness.set_index('age_band').loc['30 to 59']
print(f"Hand check, 30 to 59: selection rate (tp + fp) / n = ({mid['tp']} + {mid['fp']}) / {mid['n']} = "
      f"{(mid['tp'] + mid['fp']) / mid['n']:.4f} | TPR tp / (tp + fn) = {mid['tp']} / ({mid['tp']} + {mid['fn']}) = "
      f"{mid['tp'] / (mid['tp'] + mid['fn']):.4f}")
fairness.to_csv('fairness_by_age_band.csv', index=False)
print('Saved fairness_by_age_band.csv')

seg = pd.DataFrame({'job': df.loc[X_dev.index, 'job'], 'y': y_dev, 'pred': pred_oof})
seg['error'] = (seg['y'] != seg['pred']).astype(int)
print(f"Overall out-of-fold error rate: {seg['error'].mean():.4f}")
seg_rows = []
for job, g in seg.groupby('job'):
    tp = int(((g['pred'] == 1) & (g['y'] == 1)).sum())
    low, high = bootstrap_ci(g['error'])
    seg_rows.append({'job': job, 'n': len(g), 'positive_rate': g['y'].mean(), 'selection_rate': g['pred'].mean(),
                     'error_rate': g['error'].mean(),
                     'ci_low': low, 'ci_high': high, 'recall': tp / g['y'].sum(),
                     'precision': tp / g['pred'].sum() if g['pred'].sum() else np.nan, 'small_segment': len(g) < MIN_N})
segments = pd.DataFrame(seg_rows).sort_values('error_rate', ascending=False).reset_index(drop=True)
print(segments.round(4).to_string(index=False))
segments.to_csv('segment_errors_by_job.csv', index=False)
print('Saved segment_errors_by_job.csv')
print(f"Overall out-of-fold selection rate: {seg['pred'].mean():.4f}")

# 8. Report: every number below is taken from the variables computed above
print('\n=== 8. Report ===')
by_model = table.set_index('model')
cv_view = table.sort_values('pr_auc_mean', ascending=False)[['model', 'pr_auc_mean', 'pr_auc_std', 'roc_auc_mean',
                                                              'roc_auc_std', 'fit_time_s']]
cv_view.columns = ['Model', 'PR-AUC mean', 'PR-AUC std', 'ROC-AUC mean', 'ROC-AUC std', 'Fit time (s)']
cost_view = table[['model', 'best_threshold', 'oof_cost', 'oof_cost_at_0.5']]
cost_view.columns = ['Model', 'Best threshold', 'Expected cost', 'Expected cost at 0.5']
test_view = pd.DataFrame({'Test measure (one evaluation)': list(test),
                          'Value': [f'{v:.4f}' if isinstance(v, float) else f'{v:,}' for v in test.values()]})
perm_view = perm_table.head(5)
perm_view.columns = ['Column', 'Drop in PR-AUC', 'Std']
fair_view = fairness[['age_band', 'n', 'base_rate', 'selection_rate', 'tpr', 'fpr']]
fair_view.columns = ['Age band', 'n', 'Base rate', 'Selection rate', 'TPR', 'FPR']
seg_view = segments[['job', 'n', 'positive_rate', 'selection_rate', 'error_rate', 'ci_low', 'ci_high', 'recall',
                     'precision', 'small_segment']]
seg_view.columns = ['Job', 'n', 'Positive rate', 'Selection rate', 'Error rate', 'CI low', 'CI high', 'Recall',
                    'Precision', 'Small (< 100)']

tuned_pr, default_pr = by_model.loc['LightGBM (tuned)', 'pr_auc_mean'], by_model.loc['LightGBM (default)', 'pr_auc_mean']
low_fold, high_fold = fold_pr[SELECTED].min(), fold_pr[SELECTED].max()
inside = low_fold <= test['PR-AUC'] <= high_fold
hi, lo = fairness.loc[fairness['selection_rate'].idxmax()], fairness.loc[fairness['selection_rate'].idxmin()]
tpr_hi, tpr_lo = fairness.loc[fairness['tpr'].idxmax()], fairness.loc[fairness['tpr'].idxmin()]
smallest = fairness.loc[fairness['n'].idxmin()]
worst, second, best_seg = segments.iloc[0], segments.iloc[1], segments.iloc[-1]
n_small = int(segments['small_segment'].sum())
base_gap = fairness['base_rate'].max() - fairness['base_rate'].min()
ratios = ', '.join(f'{r.age_band} {r.selection_to_base:.2f}' for r in
                   fairness.sort_values('selection_to_base', ascending=False).itertuples())

lines = [
    '# DepositPilot: Model Selection Report',
    '## Question',
    'Which clients should the agents call first? The model ranks bank clients by how likely they are to subscribe to '
    f"a term deposit. Data: UCI Bank Marketing (`bank-full.csv`), {len(df):,} past calls, {y.mean():.1%} of them a yes.",
    '## Protocol',
    '- **Leakage:** `duration` is the length of the last call, known only after the call has happened, so a model '
    'using it cannot help decide whom to call. It was dropped before modelling and the script asserts it is not a feature.',
    f"- **Data:** text columns one-hot encoded with 'unknown' kept as its own category ({X.shape[1]} features); "
    f"`pdays` = -1 (never contacted before, {int((df['pdays'] == -1).sum()):,} rows) is kept as a value.",
    f'- **Split:** stratified 80/20 (random_state={RANDOM_STATE}): {len(X_dev):,} development and {len(X_test):,} '
    f'test rows, positive rate {y_dev.mean():.3f} in both. The test set is used once, for the selected model, and '
    'afterwards only for the explanations.',
    f'- **Metric:** PR-AUC next to its baseline, the positive rate ({y.mean():.3f}); ROC-AUC as a reference. Accuracy '
    f'is not used: always saying no is already {1 - y.mean():.1%} accurate and finds nobody. All models share one '
    'StratifiedKFold(5, shuffle=True, random_state=42).',
    '- **Candidates:** a same-probability baseline, logistic regression (scaled inside a pipeline), a 300-tree Random '
    'Forest and a 300-tree LightGBM (learning rate 0.05), all with balanced class weights, plus a tuned LightGBM '
    '(tree count by early stopping, 50 rounds, binary log loss, on a 25% validation split of the development set; '
    'five settings by RandomizedSearchCV, 10 combinations, PR-AUC, development set only).',
    f'- **Costs (teaching assumptions, not bank figures):** a missed subscriber costs {COST_FN} units, a wasted call '
    f'{COST_FP}. Each model gets the threshold between 0.05 and 0.95 with the lowest cost on out-of-fold probabilities.',
    f'- **Decision rule (written before the results):** {DECISION_RULE}',
    '## Results',
    md_table(cv_view, 4),
    f"The baseline's PR-AUC ({base['pr_auc_mean']:.3f}) equals the positive rate and its ROC-AUC is "
    f"{base['roc_auc_mean']:.3f}. Before tuning, {top_two_before}. After tuning, {top_two}.",
    f'Early stopping chose {BEST_ITER} trees, frozen for the search, cross-validation and the final model; best '
    f'settings {search.best_params_}. '
    + ('The tuned LightGBM scored higher than the default one.' if tuned_pr > default_pr else
       f'The tuned LightGBM did not beat the default one ({tuned_pr:.4f} against {default_pr:.4f}): the tree count '
       'that minimised log loss did not give a better ranking of the clients.'),
    md_table(cost_view, 2),
    f'Policies to beat on the development set: contact nobody costs {cost_nobody:,}, contact everyone {cost_everyone:,}.',
    '## Decision',
    f'Applying the rule: **{SELECTED}** is selected at threshold {THRESHOLD:.2f}, because {reason}. It was fitted on '
    'the whole development set and scored once on the test set:',
    md_table(test_view),
    f"At {THRESHOLD:.2f} the model calls {called:.1%} of the test clients; {test[f'Precision at {THRESHOLD:.2f}']:.1%} "
    f'of those calls end with a yes (against {y_test.mean():.1%} when calling at random) and they reach '
    f"{test[f'Recall at {THRESHOLD:.2f}']:.1%} of the subscribers, at an expected cost {saving:.1%} below contacting "
    f"nobody. The test PR-AUC ({test['PR-AUC']:.4f}) is {test['PR-AUC'] - cv_row['pr_auc_mean']:+.4f} from the "
    f"cross-validation mean ({cv_row['pr_auc_mean']:.4f} +/- {cv_row['pr_auc_std']:.4f}), "
    + ('inside' if inside else 'just outside')
    + f' the range of the fold scores ({low_fold:.4f} to {high_fold:.4f}). The final model learns from all development '
    'rows, a quarter more than each fold model, and the test set is one sample; the leakage checks hold, and nothing '
    'was changed after the test.',
    '## Explanations',
    f'Explained model: {explained_name}. Permutation importance on the test set (10 shuffles), computed after all '
    'metrics, with the same model retrained once with a pure-noise column:',
    md_table(perm_view, 4),
    f"The noise column scores {noise_row['importance_mean']:.4f} +/- {noise_row['importance_std']:.4f} (rank "
    f'{noise_rank} of {len(perm_table)}). It is not among the {len(clear)} columns whose mean drop is more than twice '
    'their std, so its effect cannot be told apart from zero, like every column ranked below it. In SHAP it ranks '
    f"{shap_noise_rank} of {len(noise_abs)} (mean |SHAP| {noise_abs['noise']:.4f} against {noise_abs.iloc[0]:.4f} for "
    f'{noise_abs.index[0]}): the trees still split on a random column with many distinct values, so a SHAP rank alone '
    'does not prove a column matters.',
    'Top SHAP columns of the selected model: ' + ', '.join(f'{f} ({v:.4f})' for f, v in mean_abs.head(5).items())
    + f'. SHAP values are in {units} units, not percentage points. Additivity check for the client ranked first: base '
    f'value + SHAP values = {rebuilt:.4f}, model output = {own:.4f}. These describe what the model uses, not what makes '
    'a client subscribe, and related columns (month and day, `pdays` and `poutcome`) share importance.',
    '## Fairness',
    f'Out-of-fold predictions of the development set at threshold {THRESHOLD:.2f}:',
    md_table(fair_view, 4),
    ' | '.join(f'{k}: {v:.4f}' for k, v in gaps.items()),
    f"Selection is highest for {hi['age_band']} ({hi['selection_rate']:.3f}, base rate {hi['base_rate']:.3f}) and "
    f"lowest for {lo['age_band']} ({lo['selection_rate']:.3f}, base rate {lo['base_rate']:.3f}). Part of the gap "
    f'follows from the different base rates (base-rate gap {base_gap:.3f}), but the selection-rate gap is '
    + ('larger' if gaps['Demographic parity difference'] > base_gap else 'not larger')
    + f' and selection rate divided by base rate is {ratios}. Recall is '
    f"{tpr_hi['tpr']:.3f} for {tpr_hi['age_band']} and {tpr_lo['tpr']:.3f} for {tpr_lo['age_band']}. "
    + ('The disparate impact ratio is below 0.8: the four-fifths rule raises a warning flag, not a legal verdict. '
       if four_fifths else 'The disparate impact ratio is at least 0.8, so no four-fifths flag, which is not proof of '
       'fairness. ')
    + f"The smallest band ({smallest['age_band']}, {smallest['n']:,} rows) gives the least precise rates. Hand check "
    f"for 30 to 59: selection rate ({mid['tp']} + {mid['fp']}) / {mid['n']} = {(mid['tp'] + mid['fp']) / mid['n']:.4f}, "
    f"TPR {mid['tp']} / ({mid['tp']} + {mid['fn']}) = {mid['tp'] / (mid['tp'] + mid['fn']):.4f}. No fix was applied: "
    "using age, or a threshold per band, is a decision for the bank's compliance team.",
    '## Segment findings',
    '**Exploratory:** found by looking, not tested in advance; leads to check on new data, causes not verified. Same '
    'out-of-fold predictions; 95% interval from 1,000 bootstrap resamples of the rows inside each job.',
    md_table(seg_view, 3),
    f"Exploratory finding: the error rate is highest for {worst['job']} ({worst['error_rate']:.3f}, "
    f"{worst['ci_low']:.3f} to {worst['ci_high']:.3f}) and {second['job']} ({second['error_rate']:.3f}, "
    f"{second['ci_low']:.3f} to {second['ci_high']:.3f}), against {seg['error'].mean():.3f} overall and "
    f"{best_seg['error_rate']:.3f} for {best_seg['job']}. The model calls {worst['selection_rate']:.1%} of "
    f"{worst['job']} and {second['selection_rate']:.1%} of {second['job']} clients against {seg['pred'].mean():.1%} "
    'overall, so more calls may mean more wrong calls; a possible cause, not a verified one. '
    + (f'{n_small} job segments have fewer than {MIN_N} rows and are flagged.' if n_small else
       f'No job has fewer than {MIN_N} rows, so none is flagged as small.'),
    '## Limitations',
    '- One older phone campaign of one Portuguese bank: behaviour, products and economic conditions may differ today.',
    f'- The costs ({COST_FN} and {COST_FP}) are teaching assumptions; real costs would change the threshold and maybe '
    'the selected model.',
    '- The data is ordered in time (month and day) but the splits are random, so results may be more optimistic than '
    'on a later period.',
    '- Balanced class weights push the probabilities up and they are not calibrated, so a score is not a true chance '
    'of subscribing.',
    '- The fairness check covers three age bands at one threshold: a basic audit, not a legal or ethical clearance.',
    '- Importance, SHAP and segments describe model behaviour on observational data, not causes, and SHAP gave weight '
    'to the noise column.',
    '- Five folds and one test split give a rough idea of uncertainty, and the fit times depend on the machine.',
    '- `poutcome` and `pdays` depend on how earlier contacts were recorded, which may not hold in a real deployment.',
]
report = '\n\n'.join(lines) + '\n'
with open('model_selection_report.md', 'w', encoding='utf-8') as f:
    f.write(report)
print('Saved model_selection_report.md |', len(report.split()), 'words')
print(f'Run time: {(time.time() - start) / 60:.1f} minutes')
