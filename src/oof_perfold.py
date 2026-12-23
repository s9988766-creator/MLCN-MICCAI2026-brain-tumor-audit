# -*- coding: utf-8 -*-
"""
oof_perfold.py — CORRECT 5-fold-consistent interpretability (per-fold, then mean±std)
=====================================================================================
The pooled OOF features mix 5 different models, so per-DIMENSION analyses
(correlation) are invalid across the pool. The correct way: for each fold,
use that fold's model on ITS held-out samples (a single consistent feature
space) -> compute clustering ARI and CNN<->radiomic correlation -> average
over the 5 folds. Subsetting the saved OOF features by fold gives exactly the
single-model space for that fold.

Reads the saved oof_* features; writes results/oof_perfold_interpretability.csv.
"""
from pipeline_config import *
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.stats import rankdata

SEED = 42
lbl = pd.read_csv(FEATURES / 'oof_labels.csv')          # stem, class_id, class_name, fold
pre = np.load(FEATURES / 'oof_cnn_pretrained.npy')
ft = np.load(FEATURES / 'oof_cnn_finetuned.npy')
radio = pd.read_csv(out(5, 'radiomics_selected.csv', 'features'))
rfeat = [c for c in radio.columns if c not in ('stem', 'class_id', 'class_name', 'split')]
ri = radio.set_index('stem')

keep = lbl['stem'].isin(ri.index).to_numpy()
lbl = lbl[keep].reset_index(drop=True); pre = pre[keep]; ft = ft[keep]
radio_arr = ri.loc[lbl['stem'], rfeat].to_numpy()
y = lbl['class_id'].to_numpy(); folds = lbl['fold'].to_numpy()


def cluster_ari_nmi(X, dopca, yy):
    Xs = StandardScaler().fit_transform(X)
    if dopca:
        Xs = PCA(n_components=0.95, random_state=SEED).fit_transform(Xs)
    km = KMeans(3, random_state=SEED, n_init=10).fit(Xs)
    return adjusted_rand_score(yy, km.labels_), normalized_mutual_info_score(yy, km.labels_)


def frac_gt(cnn, rad):
    Rc = np.apply_along_axis(rankdata, 0, cnn); Rr = np.apply_along_axis(rankdata, 0, rad)
    Rc = (Rc - Rc.mean(0)) / (Rc.std(0) + 1e-12); Rr = (Rr - Rr.mean(0)) / (Rr.std(0) + 1e-12)
    maxr = np.abs((Rc.T @ Rr) / len(cnn)).max(1)
    return float((maxr > 0.5).mean()), float(np.median(maxr))


rows = []
for k in sorted(set(folds.tolist())):
    s = folds == k
    ari_ft, nmi_ft = cluster_ari_nmi(ft[s], True, y[s])
    ari_pre, _ = cluster_ari_nmi(pre[s], True, y[s])
    ari_rad, _ = cluster_ari_nmi(radio_arr[s], False, y[s])
    fg_ft, med_ft = frac_gt(ft[s], radio_arr[s])
    fg_pre, med_pre = frac_gt(pre[s], radio_arr[s])
    rows.append(dict(fold=k, n=int(s.sum()), ari_ft=ari_ft, nmi_ft=nmi_ft,
                     ari_pre=ari_pre, ari_rad=ari_rad,
                     frac_ft=fg_ft, frac_pre=fg_pre, med_ft=med_ft, med_pre=med_pre))

R = pd.DataFrame(rows)
print('=== per-fold (each fold model on its held-out samples) ===')
print(R.round(4).to_string(index=False))
print('\n=== mean ± std over 5 folds ===')
for c, lab in [('ari_ft', 'clustering ARI  (fine-tuned)'),
               ('ari_pre', 'clustering ARI  (pretrained)'),
               ('ari_rad', 'clustering ARI  (radiomics)'),
               ('nmi_ft', 'clustering NMI  (fine-tuned)'),
               ('frac_ft', 'corr frac>0.5   (fine-tuned)'),
               ('frac_pre', 'corr frac>0.5   (pretrained)'),
               ('med_ft', 'corr median|r|  (fine-tuned)')]:
    print(f'  {lab:30s}: {R[c].mean():.4f} ± {R[c].std():.4f}')
R.to_csv(RESULTS / 'oof_perfold_interpretability.csv', index=False)
print('\nsaved -> results/oof_perfold_interpretability.csv')
