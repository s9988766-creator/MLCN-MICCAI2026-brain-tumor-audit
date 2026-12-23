# -*- coding: utf-8 -*-
"""Per-class concept alignment (Layer B, OOF): does each tumor class's CNN
features correlate with radiomics? Computed per fold (consistent feature space)
then averaged. Corroborates the per-class Grad-CAM finding with a 2nd layer.
Writes results/oof_perclass_alignment.csv + figure perclass_alignment.png."""
from pipeline_config import *
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import rankdata

CN = ['glioma', 'meningioma', 'pituitary']
lbl = pd.read_csv(FEATURES / 'oof_labels.csv')           # stem, class_name, fold
pre = np.load(FEATURES / 'oof_cnn_pretrained.npy')
ft = np.load(FEATURES / 'oof_cnn_finetuned.npy')
radio = pd.read_csv(out(5, 'radiomics_selected.csv', 'features'))
rfeat = [c for c in radio.columns if c not in ('stem', 'class_id', 'class_name', 'split')]
ri = radio.set_index('stem')
keep = lbl['stem'].isin(ri.index).to_numpy()
lbl = lbl[keep].reset_index(drop=True); pre = pre[keep]; ft = ft[keep]
folds = lbl['fold'].to_numpy(); cls = lbl['class_name'].to_numpy()


def maxr(cnn, rad):
    Rc = np.apply_along_axis(rankdata, 0, cnn); Rr = np.apply_along_axis(rankdata, 0, rad)
    Rc = (Rc - Rc.mean(0)) / (Rc.std(0) + 1e-12); Rr = (Rr - Rr.mean(0)) / (Rr.std(0) + 1e-12)
    return np.abs((Rc.T @ Rr) / len(cnn)).max(1)


def perclass(feats, c):
    fr, md = [], []
    for k in sorted(set(folds.tolist())):
        s = (cls == c) & (folds == k)
        if s.sum() < 30:
            continue
        rad = ri.loc[lbl['stem'][s], rfeat].to_numpy()
        m = maxr(feats[s], rad)
        fr.append(float((m > 0.5).mean())); md.append(float(np.median(m)))
    return np.mean(fr), np.std(fr), np.mean(md), np.std(md)


rows = []
for c in CN:
    ffm, ffs, fmm, fms = perclass(ft, c)
    pfm, pfs, pmm, pms = perclass(pre, c)
    rows.append({'class': c, 'ft_frac': ffm, 'ft_frac_sd': ffs, 'ft_med': fmm,
                 'pre_frac': pfm, 'pre_med': pmm})
    print(f'{c:11} finetuned frac>0.5 {ffm:.3f}±{ffs:.3f} (med {fmm:.3f}) | '
          f'pretrained frac>0.5 {pfm:.3f} (med {pmm:.3f})', flush=True)
R = pd.DataFrame(rows)
R.to_csv(RESULTS / 'oof_perclass_alignment.csv', index=False)

# figure: per-class frac>0.5 (finetuned vs pretrained), error bars = std over folds
x = np.arange(len(CN)); w = 0.36
fig, ax = plt.subplots(figsize=(5.4, 3.6))
ax.bar(x - w/2, R['ft_frac'], w, yerr=R['ft_frac_sd'], capsize=3, label='Fine-tuned', color='#2c7fb8')
ax.bar(x + w/2, R['pre_frac'], w, label='Pretrained', color='#bdbdbd')
ax.set_xticks(x); ax.set_xticklabels(CN)
ax.set_ylabel(r'Strongly-aligned fraction $\rho_{0.5}$')
ax.set_title('Per-class CNN–radiomic concept alignment (OOF)')
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout(); plt.savefig(RESULTS / 'perclass_alignment.png', dpi=140, bbox_inches='tight')
print('\nsaved -> results/oof_perclass_alignment.csv + perclass_alignment.png')
