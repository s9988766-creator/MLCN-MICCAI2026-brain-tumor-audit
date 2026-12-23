# -*- coding: utf-8 -*-
"""
radiomics_5fold_baseline.py — supervised radiomics baselines under the SAME
official patient-wise 5-fold (consistent with the CNN). Reports mean +/- std.
Writes results/radiomics_5fold_baselines.csv (does not touch the single-split 05b).
"""
from pipeline_config import *
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

SEED = 42
radio = pd.read_csv(out(5, 'radiomics_selected.csv', 'features'))
fold_map = pd.read_csv(FEATURES / 'oof_labels.csv').set_index('stem')['fold'].to_dict()
radio['fold'] = radio['stem'].map(fold_map)
radio = radio.dropna(subset=['fold']).reset_index(drop=True)
radio['fold'] = radio['fold'].astype(int)
feat = [c for c in radio.columns if c not in ('stem', 'class_id', 'class_name', 'split', 'fold')]
X = radio[feat].to_numpy(); y = radio['class_id'].to_numpy(); folds = radio['fold'].to_numpy()
print(f'n = {len(radio)} | features = {len(feat)} | folds = {sorted(set(folds.tolist()))}')

clfs = {
    'KNN (k=5)':    lambda: KNeighborsClassifier(5),
    'KNN (k=15)':   lambda: KNeighborsClassifier(15),
    'SVM (RBF)':    lambda: SVC(kernel='rbf', C=1.0, gamma='scale', random_state=SEED),
    'SVM (linear)': lambda: SVC(kernel='linear', C=1.0, random_state=SEED),
    'RandomForest': lambda: RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
    'LogisticReg':  lambda: LogisticRegression(max_iter=2000, random_state=SEED),
}

rows = []
for name, mk in clfs.items():
    accs, f1s = [], []
    for k in sorted(set(folds.tolist())):
        tr, te = folds != k, folds == k
        sc = StandardScaler().fit(X[tr])
        clf = mk().fit(sc.transform(X[tr]), y[tr])
        p = clf.predict(sc.transform(X[te]))
        accs.append(accuracy_score(y[te], p))
        f1s.append(f1_score(y[te], p, average='macro'))
    rows.append({'classifier': name,
                 'acc_mean': float(np.mean(accs)), 'acc_std': float(np.std(accs)),
                 'f1_mean': float(np.mean(f1s)), 'f1_std': float(np.std(f1s))})

R = pd.DataFrame(rows).sort_values('acc_mean', ascending=False).reset_index(drop=True)
print('\n=== radiomics supervised baselines (official 5-fold, mean +/- std) ===')
for _, r in R.iterrows():
    print(f"  {r['classifier']:<14} acc {r['acc_mean']:.4f} +/- {r['acc_std']:.4f}"
          f" | macroF1 {r['f1_mean']:.4f}")
R.to_csv(RESULTS / 'radiomics_5fold_baselines.csv', index=False)
print('\n(compare: fine-tuned ResNet50 5-fold 0.9646 +/- 0.0139)')
print('saved -> results/radiomics_5fold_baselines.csv')
