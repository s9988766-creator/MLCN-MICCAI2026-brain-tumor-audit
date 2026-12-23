# -*- coding: utf-8 -*-
"""
oof_category_breakdown.py — Layer B per-category concept alignment under OOF.
For each radiomic category (intensity / texture / shape), compute per-CNN-dim
max|Spearman r| over that category's features, then frac>0.5 and median, PER
FOLD (single consistent feature space), averaged over the 5 folds (mean+/-std).
pretrained vs finetuned. Writes results/oof_category_breakdown.csv.
"""
from pipeline_config import *
import numpy as np
import pandas as pd
from scipy.stats import rankdata

lbl = pd.read_csv(FEATURES / 'oof_labels.csv')
pre = np.load(FEATURES / 'oof_cnn_pretrained.npy')
ft = np.load(FEATURES / 'oof_cnn_finetuned.npy')
radio = pd.read_csv(out(5, 'radiomics_selected.csv', 'features'))
rfeat = [c for c in radio.columns if c not in ('stem', 'class_id', 'class_name', 'split')]
cats = {
    'intensity': [c for c in rfeat if c.startswith('firstorder')],
    'texture':   [c for c in rfeat if c.startswith('glcm')],
    'shape':     [c for c in rfeat if c.startswith('shape2D')],
}
ri = radio.set_index('stem')
keep = lbl['stem'].isin(ri.index).to_numpy()
lbl = lbl[keep].reset_index(drop=True); pre = pre[keep]; ft = ft[keep]
folds = lbl['fold'].to_numpy()
print('category sizes:', {k: len(v) for k, v in cats.items()})


def maxr_over(cnn, rad):
    Rc = np.apply_along_axis(rankdata, 0, cnn); Rr = np.apply_along_axis(rankdata, 0, rad)
    Rc = (Rc - Rc.mean(0)) / (Rc.std(0) + 1e-12); Rr = (Rr - Rr.mean(0)) / (Rr.std(0) + 1e-12)
    return np.abs((Rc.T @ Rr) / len(cnn)).max(1)


def perfold(feats, cols):
    fr, md = [], []
    for k in sorted(set(folds.tolist())):
        s = folds == k
        rad = ri.loc[lbl['stem'][s], cols].to_numpy()
        mr = maxr_over(feats[s], rad)
        fr.append(float((mr > 0.5).mean())); md.append(float(np.median(mr)))
    return np.mean(fr), np.std(fr), np.mean(md), np.std(md)


rows = []
for catname, cols in cats.items():
    for fname, F in [('pretrained', pre), ('finetuned', ft)]:
        fm, fs, mm, ms = perfold(F, cols)
        rows.append({'category': catname, 'n_feat': len(cols), 'model': fname,
                     'frac_gt0.5_mean': fm, 'frac_gt0.5_std': fs,
                     'median_mean': mm, 'median_std': ms})
R = pd.DataFrame(rows)
print('\n=== OOF per-category concept alignment (per-fold mean +/- std) ===')
for _, r in R.iterrows():
    print(f"  {r['category']:<9} ({r['n_feat']}) {r['model']:<10} "
          f"frac>0.5 {r['frac_gt0.5_mean']:.4f}+/-{r['frac_gt0.5_std']:.4f} | "
          f"median {r['median_mean']:.4f}+/-{r['median_std']:.4f}")
R.to_csv(RESULTS / 'oof_category_breakdown.csv', index=False)
print('\nsaved -> results/oof_category_breakdown.csv')
