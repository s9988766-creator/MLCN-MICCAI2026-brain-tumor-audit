# -*- coding: utf-8 -*-
"""OOF 5-fold consistent version of the 3-panel concept-alignment figure
(the rich version: heatmap + per-feature bars + histogram).

Unlike notebooks_pipeline/08_correlation_analysis.py (single split, pooled ->
inflated, NOT consistent with the 5-fold model), every CNN<->radiomic Spearman
correlation here is computed PER FOLD inside that fold's own 2048-d feature
space, then aggregated. This matches Table 3 / the paper.

  (a) heatmap : top-40 fine-tuned dims of a REPRESENTATIVE fold vs 19 radiomics
  (b) bars    : per-feature best |Spearman r|, fold-mean +/- std, pre vs ft
  (c) hist    : distribution of per-dim max|r| pooled over folds, pre vs ft

Writes results/concept_alignment_3panel.png
"""
from pipeline_config import *
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import rankdata

REP_FOLD = 1          # fold shown in the heatmap (illustrative)
TOP_N = 40

lbl = pd.read_csv(FEATURES / 'oof_labels.csv')            # stem, class_name, fold
pre = np.load(FEATURES / 'oof_cnn_pretrained.npy')
ft = np.load(FEATURES / 'oof_cnn_finetuned.npy')
radio = pd.read_csv(out(5, 'radiomics_selected.csv', 'features'))
rfeat = [c for c in radio.columns if c not in ('stem', 'class_id', 'class_name', 'split')]
ri = radio.set_index('stem')

keep = lbl['stem'].isin(ri.index).to_numpy()
lbl = lbl[keep].reset_index(drop=True); pre = pre[keep]; ft = ft[keep]
folds = lbl['fold'].to_numpy()
fold_ids = sorted(set(folds.tolist()))
print(f'samples {len(lbl)}  folds {fold_ids}  radiomics {len(rfeat)}', flush=True)


def spearman_mat(cnn, rad):
    """(n_dims x n_radio) signed Spearman correlation."""
    Rc = np.apply_along_axis(rankdata, 0, cnn)
    Rr = np.apply_along_axis(rankdata, 0, rad)
    Rc = (Rc - Rc.mean(0)) / (Rc.std(0) + 1e-12)
    Rr = (Rr - Rr.mean(0)) / (Rr.std(0) + 1e-12)
    return (Rc.T @ Rr) / len(cnn)


# per-fold correlation matrices
perfeat_pre, perfeat_ft = [], []      # (folds x n_radio) best |r| per feature
perdim_pre, perdim_ft = [], []        # pooled per-dim max|r|
hm_mat = None
for k in fold_ids:
    s = folds == k
    rad = ri.loc[lbl['stem'][s], rfeat].to_numpy()
    Cp = spearman_mat(pre[s], rad)
    Cf = spearman_mat(ft[s], rad)
    perfeat_pre.append(np.abs(Cp).max(0))         # best dim per feature
    perfeat_ft.append(np.abs(Cf).max(0))
    perdim_pre.append(np.abs(Cp).max(1))          # best feature per dim
    perdim_ft.append(np.abs(Cf).max(1))
    if k == REP_FOLD:
        hm_mat = Cf                               # signed, for heatmap

perfeat_pre = np.vstack(perfeat_pre); perfeat_ft = np.vstack(perfeat_ft)
perdim_pre = np.concatenate(perdim_pre); perdim_ft = np.concatenate(perdim_ft)

# order features by fold-mean ft best |r| (descending)
mean_ft = perfeat_ft.mean(0); mean_pre = perfeat_pre.mean(0)
sd_ft = perfeat_ft.std(0); sd_pre = perfeat_pre.std(0)
order = np.argsort(-mean_ft)
feat_sorted = [rfeat[i] for i in order]

# ---- figure ---------------------------------------------------------------
fig = plt.figure(figsize=(14, 11))
gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.30)

# (a) heatmap: top-40 ft dims of representative fold
ax = fig.add_subplot(gs[0, :])
maxabs = np.abs(hm_mat).max(1)
top_idx = np.argsort(-maxabs)[:TOP_N]
sub = hm_mat[np.ix_(top_idx, order)]
im = ax.imshow(sub, cmap='coolwarm', vmin=-0.8, vmax=0.8, aspect='auto')
ax.set_xticks(range(len(feat_sorted))); ax.set_xticklabels(feat_sorted, rotation=90, fontsize=7)
ax.set_yticks(range(TOP_N)); ax.set_yticklabels([f'dim {i}' for i in top_idx], fontsize=6)
ax.set_title(f'(a) Top {TOP_N} fine-tuned CNN dims (by max |Spearman r|) vs radiomic '
             f'features  [representative fold {REP_FOLD}]\nRed = positive, Blue = negative')
fig.colorbar(im, ax=ax, shrink=0.8)

# (b) per-feature best |r|, fold-mean +/- std
ax = fig.add_subplot(gs[1, 0])
x = np.arange(len(feat_sorted)); w = 0.4
ax.barh(x - w/2, mean_pre[order], w, xerr=sd_pre[order], capsize=2,
        label='Pretrained', color='#888888', error_kw={'lw': .7})
ax.barh(x + w/2, mean_ft[order], w, xerr=sd_ft[order], capsize=2,
        label='Fine-tuned', color='#d62728', error_kw={'lw': .7})
ax.set_yticks(x); ax.set_yticklabels(feat_sorted, fontsize=7); ax.invert_yaxis()
ax.set_xlabel('Max |Spearman r| (any CNN dim, fold-mean $\\pm$ sd)')
ax.set_title('(b) Best CNN$\\leftrightarrow$radiomic correlation per feature')
ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='x'); ax.set_xlim(0, 1)

# (c) histogram of per-dim max|r| pooled over folds
ax = fig.add_subplot(gs[1, 1])
ax.hist(perdim_pre, bins=50, alpha=0.55, label='Pretrained', color='#888888')
ax.hist(perdim_ft, bins=50, alpha=0.55, label='Fine-tuned', color='#d62728')
ax.axvline(0.5, color='k', ls='--', lw=.8)
ax.set_xlabel('Max |Spearman r| (vs any radiomic feature)')
ax.set_ylabel(f'CNN dims (pooled over {len(fold_ids)} folds)')
ax.set_title('(c) How many CNN dims look like a radiomic feature?')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
o = RESULTS / 'concept_alignment_3panel.png'
plt.savefig(o, dpi=130, bbox_inches='tight')
print('saved ->', o, flush=True)

# console summary
print('\n=== per-dim max|r| (pooled) ===')
for nm, a in [('Pretrained', perdim_pre), ('Fine-tuned', perdim_ft)]:
    print(f'  {nm:11} median {np.median(a):.3f}  p95 {np.percentile(a,95):.3f}  '
          f'>0.5: {100*(a>0.5).mean():.1f}%')
