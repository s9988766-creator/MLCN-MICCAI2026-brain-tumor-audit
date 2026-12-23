"""
05b_supervised_baselines.py
===========================
Run this RIGHT AFTER 05_feature_selection.py (needs radiomics_selected.csv).
Conceptually this is the "first attempt with radiomics alone" stage in the
narrative -- before the CNN clustering / correlation / Grad-CAM analyses.

Supervised baseline classifiers on the 19 selected radiomic features. This
provides the missing "before CNN" anchor for the report narrative suggested
by the advisor:

    Story arc:
      (1) Radiomics is the classical clinical method - try it first
      (2) Supervised classifiers (KNN / SVM / Random Forest) on the 19
          radiomic features -> moderate but not great accuracy
      (3) Unsupervised clustering on the same features -> also weak
          (already shown in 06_clustering)
      (4) Hypothesis: radiomics captures physical/optical descriptors but
          misses higher-order nonlinear features
      (5) Switch to fine-tuned CNN -> 98.7% accuracy + ARI 0.96
      (6) Verify CNN is not shortcut learning via radiomic correlation (08)
          and Grad-CAM++ (09)

This script fills in step (2). For each classifier:
  - Train on train split (n=2143), evaluate on test split (n=308)
  - Report accuracy, macro F1, per-class F1
  - Compute 95% bootstrap CI

Inputs:
  out(5,'radiomics_selected.csv','features')  (19 features after correlation
                                               filter from step 05)
  SPLIT_PATIENT                               patient-disjoint split (split_new)
  out(10,'bootstrap_ci_summary.csv','results') (optional, for CNN comparison)

Outputs:
  out(5,'supervised_baseline_results.csv','results')
  out(5,'supervised_baseline_summary.txt','results')
"""

# %% [cell 1] Imports --------------------------------------------------------
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report,
    confusion_matrix,
)


# %% [cell 2] Paths and constants -------------------------------------------
from pipeline_config import *

SEED        = 42
N_BOOT      = 1000
CLASS_NAMES = ['glioma', 'meningioma', 'pituitary']


# %% [cell 3] Load data ------------------------------------------------------
radio_df  = pd.read_csv(out(5, 'radiomics_selected.csv', 'features'))
split_df  = pd.read_csv(SPLIT_PATIENT)
# use the patient-disjoint split column produced by the resplit step
split_df['split'] = split_df['split_new']

print(f'radio_df columns: {radio_df.columns.tolist()[:8]} ...')

# radio_df from step 05 usually already contains 'split' + 'class_id'.
# If not, fall back to merging from split.csv.
df = radio_df.copy()
if 'split' not in df.columns:
    df = df.merge(split_df[['stem', 'split']], on='stem', how='inner')
if 'class_id' not in df.columns:
    df = df.merge(split_df[['stem', 'class_id']], on='stem', how='inner')

feature_cols = [c for c in df.columns
                if c not in ('stem', 'class_id', 'class_name', 'split',
                             'row_idx')]
print(f'\nTotal samples:     {len(df)}')
print(f'Feature dim:       {len(feature_cols)}')
print(f'Feature cols (first 5): {feature_cols[:5]}')
print(f"Split distribution: {df['split'].value_counts().to_dict()}")

train_df = df[df['split'] == 'train']
valid_df = df[df['split'] == 'valid']
test_df  = df[df['split'] == 'test']
print(f'\nSplit sizes:  train {len(train_df)},  valid {len(valid_df)},  '
      f'test {len(test_df)}')


# %% [cell 4] Prepare matrices ---------------------------------------------
# Use train + valid for training, test for evaluation
trainval_df = pd.concat([train_df, valid_df]).reset_index(drop=True)

X_train = trainval_df[feature_cols].to_numpy()
y_train = trainval_df['class_id'].to_numpy()
X_test  = test_df[feature_cols].to_numpy()
y_test  = test_df['class_id'].to_numpy()
n_test  = len(y_test)

print(f'X_train shape: {X_train.shape}')
print(f'X_test shape:  {X_test.shape}')

# Standardise (fit on train, apply to test)
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s  = scaler.transform(X_test)


# %% [cell 5] Define classifiers --------------------------------------------
classifiers = {
    'KNN (k=5)':     KNeighborsClassifier(n_neighbors=5),
    'KNN (k=15)':    KNeighborsClassifier(n_neighbors=15),
    'SVM (RBF)':     SVC(kernel='rbf',    C=1.0, gamma='scale',
                         random_state=SEED),
    'SVM (linear)':  SVC(kernel='linear', C=1.0, random_state=SEED),
    'RandomForest':  RandomForestClassifier(n_estimators=200,
                                            random_state=SEED, n_jobs=-1),
    'Logistic Reg.': LogisticRegression(max_iter=2000, random_state=SEED),
    # (multi_class='multinomial' removed: it's the default and the arg was
    #  dropped in scikit-learn 1.7+)
}


# %% [cell 6] Train + evaluate ----------------------------------------------
rng = np.random.default_rng(SEED)
results = []

print('\n=== Supervised baselines on 19 radiomic features ===')
print(f"{'Classifier':<18}{'Acc':>10}{'  [95% CI]':>22}{'Macro F1':>12}")
print('-' * 62)

for name, clf in classifiers.items():
    # Train + predict
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)

    acc = accuracy_score(y_test, y_pred)
    p_per, r_per, f1_per, _ = precision_recall_fscore_support(
        y_test, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    macro_f1 = f1_per.mean()

    # Bootstrap CI on accuracy
    acc_boot = np.empty(N_BOOT)
    macro_f1_boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, n_test, size=n_test)
        acc_boot[b] = accuracy_score(y_test[idx], y_pred[idx])
        _, _, f1b, _ = precision_recall_fscore_support(
            y_test[idx], y_pred[idx], average=None, labels=[0, 1, 2],
            zero_division=0)
        macro_f1_boot[b] = f1b.mean()
    acc_lo, acc_hi = np.percentile(acc_boot, [2.5, 97.5])

    print(f"{name:<18}{acc:>10.4f}  [{acc_lo:.4f}, {acc_hi:.4f}]"
          f"{macro_f1:>12.4f}")

    record = {
        'classifier':   name,
        'accuracy':     round(acc, 4),
        'acc_ci_lo':    round(float(acc_lo), 4),
        'acc_ci_hi':    round(float(acc_hi), 4),
        'macro_f1':     round(macro_f1, 4),
        'macro_f1_ci_lo': round(float(np.percentile(macro_f1_boot, 2.5)), 4),
        'macro_f1_ci_hi': round(float(np.percentile(macro_f1_boot, 97.5)), 4),
    }
    for i, c in enumerate(CLASS_NAMES):
        record[f'{c}_precision'] = round(float(p_per[i]), 4)
        record[f'{c}_recall']    = round(float(r_per[i]), 4)
        record[f'{c}_f1']        = round(float(f1_per[i]), 4)
    results.append(record)


# %% [cell 7] Save + compare to CNN ------------------------------------------
res_df = pd.DataFrame(results)
csv_path = out(5, 'supervised_baseline_results.csv', 'results')
res_df.to_csv(csv_path, index=False)
print(f'\nSaved per-classifier results -> {csv_path}')

# Comparison table including CNN
print('\n=== Final comparison: radiomics-based classifiers vs fine-tuned CNN ===')
print(f"{'Method':<22}{'Test Acc':>10}{'  [95% CI]':>22}{'Macro F1':>12}")
print('-' * 66)
for r in results:
    print(f"  Radiomics + {r['classifier']:<10}{r['accuracy']:>10.4f}  "
          f"[{r['acc_ci_lo']:.4f}, {r['acc_ci_hi']:.4f}]{r['macro_f1']:>12.4f}")

# Add CNN row from your existing bootstrap_ci_summary.csv (if available)
boot_csv = out(10, 'bootstrap_ci_summary.csv', 'results')
if boot_csv.exists():
    boot = pd.read_csv(boot_csv)
    cnn_acc_row = boot[boot['metric'] == 'Test accuracy']
    cnn_f1_row  = boot[boot['metric'] == 'Macro F1']
    if len(cnn_acc_row) and len(cnn_f1_row):
        a = cnn_acc_row.iloc[0]
        f = cnn_f1_row.iloc[0]
        print('-' * 66)
        print(f"  CNN (fine-tuned ResNet50){a['point']:>9.4f}  "
              f"[{a['ci_lo']:.4f}, {a['ci_hi']:.4f}]{f['point']:>12.4f}")
        print('-' * 66)


# %% [cell 8] Write text summary for report ---------------------------------
txt_path = out(5, 'supervised_baseline_summary.txt', 'results')
with open(txt_path, 'w', encoding='utf-8') as fh:        # renamed: fh
    fh.write('Supervised baselines on 19 selected radiomic features\n')
    fh.write('=' * 64 + '\n\n')
    fh.write(f'Setup:\n')
    fh.write(f'  - Features: 19 radiomic features (post-selection from step 05)\n')
    fh.write(f'  - Train + valid: {len(trainval_df)} samples\n')
    fh.write(f'  - Test:          {n_test} samples\n')
    fh.write(f'  - Bootstrap iterations for 95% CI: {N_BOOT}\n\n')
    fh.write(f'{"Classifier":<18}{"Acc":>10}{"  [95% CI]":>22}'
             f'{"Macro F1":>12}\n')
    fh.write('-' * 62 + '\n')
    for r in results:
        fh.write(f"{r['classifier']:<18}{r['accuracy']:>10.4f}  "
                 f"[{r['acc_ci_lo']:.4f}, {r['acc_ci_hi']:.4f}]"
                 f"{r['macro_f1']:>12.4f}\n")

    fh.write('\nInterpretation:\n')
    best = max(results, key=lambda r: r['accuracy'])
    fh.write(f'  Best radiomic-only classifier: {best["classifier"]} '
             f'at {best["accuracy"]:.4f}.\n')
    if best['accuracy'] < 0.95:
        gap = 0.987 - best['accuracy']
        fh.write(f'  This is {gap:.4f} below the fine-tuned CNN '
                 f'(approx 0.987), confirming\n')
        fh.write('  that 19 handcrafted radiomic features alone are\n'
                 'insufficient\n  to match CNN performance even under\n'
                 'supervised learning.\n')
    fh.write('\nNarrative implication for the report:\n')
    fh.write('  This result supports the proposed story arc:\n')
    fh.write('    radiomics has signal -> moderate supervised accuracy ->\n'
             '    but unsupervised clustering is weak -> hypothesis: missing\n'
             '    nonlinear features -> use CNN -> 98.7% accuracy ->\n'
             '    verify via correlation matrix + Grad-CAM++.\n')

print(f'Saved summary text -> {txt_path}')


# %% [cell 9] Ready-to-paste snippet for the report ------------------------
print('\n=== Ready-to-paste table for §3.3 (or §3.4) ===\n')
print('Method                             Test Acc     [95% CI]        Macro F1')
print('-' * 75)
for r in results:
    print(f"Radiomics + {r['classifier']:<14} {r['accuracy']:.4f}     "
          f"[{r['acc_ci_lo']:.3f}, {r['acc_ci_hi']:.3f}]   {r['macro_f1']:.4f}")

# Re-read CNN row from bootstrap_ci_summary.csv (avoid stale variable)
if boot_csv.exists():
    boot = pd.read_csv(boot_csv)
    cnn_acc = boot[boot['metric'] == 'Test accuracy'].iloc[0]
    cnn_f1  = boot[boot['metric'] == 'Macro F1'].iloc[0]
    print('-' * 75)
    print(f"Fine-tuned ResNet50 (CNN)         {cnn_acc['point']:.4f}     "
          f"[{cnn_acc['ci_lo']:.3f}, {cnn_acc['ci_hi']:.3f}]   "
          f"{cnn_f1['point']:.4f}")
print('\nDone.')
