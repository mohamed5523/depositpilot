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
