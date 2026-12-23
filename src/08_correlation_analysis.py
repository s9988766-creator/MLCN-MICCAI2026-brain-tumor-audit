"""
08_correlation_analysis.py
==========================
The final question: does the fine-tuned CNN's 2048-d feature space
correspond to medically interpretable Radiomics features, or did it learn
discriminative shortcuts that are orthogonal to known imaging biomarkers?

For each of the 23 selected radiomic features (Sphericity, GLCM Contrast,
Entropy, ...), find which of the 2048 CNN dimensions correlates with it
most strongly, and how strongly.

  Pearson correlation   --> linear relationships
  Spearman correlation  --> any monotonic (incl. nonlinear) relationship

Two CNN feature sets are compared so we can see the EFFECT of fine-tuning:
  pretrained  baseline (what generic vision features happen to match)
  finetuned   task-specific (what did the 3-class training make the CNN see)

  >>> If fine-tuning raises the max |r| for radiomic features that have
      clear medical meaning, the CNN's learned features have medical
      interpretability.
  >>> If fine-tuning does NOT change the correlations (or lowers them),
      the CNN found shortcuts that bypass radiomic-style features.

Inputs:
  out(3,'cnn_pretrained.npy','features')
  out(3,'cnn_finetuned.npy','features')
  out(5,'radiomics_selected.csv','features')
  out(3,'labels.csv','features')

Outputs:
  out(8,'correlation_matrices.npz','results')      (all four full corr matrices)
  out(8,'best_cnn_per_radiomic.csv','results')     (per-radiomic best CNN dim)
  out(8,'correlation_analysis.png','results')      (4-panel figure)
"""

# %% [cell 1] Imports --------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata


# %% [cell 2] Paths ----------------------------------------------------------
from pipeline_config import *


# %% [cell 3] Load + align (same val+test set as steps 06/07) ---------------
labels_df = pd.read_csv(out(3, 'labels.csv', 'features'))
cnn_pre   = np.load(out(3, 'cnn_pretrained.npy', 'features'))
cnn_ft    = np.load(out(3, 'cnn_finetuned.npy', 'features'))
radio_df  = pd.read_csv(out(5, 'radiomics_selected.csv', 'features'))

radio_features = [c for c in radio_df.columns
                  if c not in ('stem', 'class_id', 'class_name', 'split')]
merged = labels_df.merge(radio_df[['stem'] + radio_features],
                         on='stem', how='inner')
analysis = merged[merged['split'].isin(('valid', 'test'))].reset_index(drop=True)

cnn_pre_a = cnn_pre[analysis['row_idx'].to_numpy()]
cnn_ft_a  = cnn_ft [analysis['row_idx'].to_numpy()]
radio_a   = analysis[radio_features].to_numpy()
N = len(analysis)
print(f'Samples: {N}')
print(f'CNN dim: {cnn_pre_a.shape[1]}')
print(f'Radiomics features: {len(radio_features)}')


# %% [cell 4] Vectorised Pearson / Spearman across all CNN x radio pairs ----
def pearson_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Pearson correlation between every column of X and every column of Y.
    Returns array of shape (n_X_cols, n_Y_cols)."""
    Xz = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    Yz = (Y - Y.mean(axis=0)) / (Y.std(axis=0) + 1e-12)
    return (Xz.T @ Yz) / X.shape[0]


def spearman_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Spearman = Pearson on column-wise ranks. Captures monotonic
    (incl. nonlinear) relationships."""
    Xr = np.apply_along_axis(rankdata, 0, X)
    Yr = np.apply_along_axis(rankdata, 0, Y)
    return pearson_corr(Xr, Yr)


# %% [cell 5] Compute all four correlation matrices --------------------------
print('Pearson  (pretrained)...');  pearson_pre  = pearson_corr (cnn_pre_a, radio_a)
print('Pearson  (fine-tuned)...');  pearson_ft   = pearson_corr (cnn_ft_a,  radio_a)
print('Spearman (pretrained)...');  spearman_pre = spearman_corr(cnn_pre_a, radio_a)
print('Spearman (fine-tuned)...');  spearman_ft  = spearman_corr(cnn_ft_a,  radio_a)
print(f'All four shape = {pearson_pre.shape}  (CNN dims x radiomic features)')


# %% [cell 6] Best CNN dim per radiomic feature ------------------------------
def best_per_radio(C: np.ndarray, names: list[str]) -> pd.DataFrame:
    """For each radiomic (column of C), report the CNN dim with the largest
    |correlation| and the signed correlation value at that dim."""
    abs_C = np.abs(C)
    best_dim = abs_C.argmax(axis=0)
    best_val = C[best_dim, np.arange(C.shape[1])]
    return pd.DataFrame({
        'radiomic':       names,
        'best_cnn_dim':   best_dim,
        'best_corr':      best_val,
        'best_abs_corr':  np.abs(best_val),
    })

best_pearson_pre  = best_per_radio(pearson_pre,  radio_features)
best_pearson_ft   = best_per_radio(pearson_ft,   radio_features)
best_spearman_pre = best_per_radio(spearman_pre, radio_features)
best_spearman_ft  = best_per_radio(spearman_ft,  radio_features)

summary = pd.DataFrame({
    'radiomic':            radio_features,
    'pearson_pre_max_abs_r':  best_pearson_pre ['best_abs_corr'].values,
    'pearson_ft_max_abs_r':   best_pearson_ft  ['best_abs_corr'].values,
    'spearman_pre_max_abs_r': best_spearman_pre['best_abs_corr'].values,
    'spearman_ft_max_abs_r':  best_spearman_ft ['best_abs_corr'].values,
})
summary['pearson_gain']  = summary['pearson_ft_max_abs_r']  - summary['pearson_pre_max_abs_r']
summary['spearman_gain'] = summary['spearman_ft_max_abs_r'] - summary['spearman_pre_max_abs_r']
summary = summary.sort_values('spearman_ft_max_abs_r', ascending=False).reset_index(drop=True)

print('\n=== Best correlation per radiomic feature (Spearman) ===')
print(summary[['radiomic', 'spearman_pre_max_abs_r',
               'spearman_ft_max_abs_r', 'spearman_gain']].round(3).to_string(index=False))


# %% [cell 7] Histogram + per-radiomic comparison + heatmap -----------------
fig = plt.figure(figsize=(14, 11))
gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.30)

# (a) Heatmap: top-40 fine-tuned CNN dims (sorted by max |spearman r|) vs
#     all radiomic features. Quickly shows which CNN channels "look like"
#     which radiomic.
ax_hm = fig.add_subplot(gs[0, :])
top_n = 40
max_abs_ft = np.abs(spearman_ft).max(axis=1)
top_idx = np.argsort(-max_abs_ft)[:top_n]
sub = spearman_ft[top_idx]
order_radio = np.argsort(-summary['spearman_ft_max_abs_r'].values)
sub = sub[:, order_radio]
labels_radio_sorted = summary['radiomic'].values
im = ax_hm.imshow(sub, cmap='coolwarm', vmin=-0.8, vmax=0.8, aspect='auto')
ax_hm.set_xticks(range(len(labels_radio_sorted)))
ax_hm.set_xticklabels(labels_radio_sorted, rotation=90, fontsize=7)
ax_hm.set_yticks(range(top_n))
ax_hm.set_yticklabels([f'dim {i}' for i in top_idx], fontsize=6)
ax_hm.set_title(f'(a) Top {top_n} fine-tuned CNN dims (by max |Spearman r|) '
                f'vs radiomic features\nRed = positive corr, Blue = negative')
fig.colorbar(im, ax=ax_hm, shrink=0.8)

# (b) Bar chart: best Spearman |r| per radiomic, pretrained vs fine-tuned
ax_bar = fig.add_subplot(gs[1, 0])
x = np.arange(len(summary))
w = 0.4
ax_bar.barh(x - w/2, summary['spearman_pre_max_abs_r'], w,
            label='Pretrained', color='#888888')
ax_bar.barh(x + w/2, summary['spearman_ft_max_abs_r'],  w,
            label='Fine-tuned',  color='#d62728')
ax_bar.set_yticks(x)
ax_bar.set_yticklabels(summary['radiomic'], fontsize=7)
ax_bar.invert_yaxis()
ax_bar.set_xlabel('Max |Spearman r| (any CNN dim)')
ax_bar.set_title('(b) Best CNN<->radiomic correlation per feature')
ax_bar.legend(fontsize=8)
ax_bar.grid(alpha=0.3, axis='x')
ax_bar.set_xlim(0, 1)

# (c) Histogram: distribution of max |r| across all CNN dims
ax_hist = fig.add_subplot(gs[1, 1])
ax_hist.hist(np.abs(spearman_pre).max(axis=1), bins=50,
             alpha=0.55, label='Pretrained', color='#888888')
ax_hist.hist(np.abs(spearman_ft ).max(axis=1), bins=50,
             alpha=0.55, label='Fine-tuned',  color='#d62728')
ax_hist.set_xlabel('Max |Spearman r| (vs any radiomic feature)')
ax_hist.set_ylabel('Number of CNN dims (out of 2048)')
ax_hist.set_title('(c) How many CNN dims look like a radiomic feature?')
ax_hist.legend(fontsize=8)
ax_hist.grid(alpha=0.3)

plt.tight_layout()
out_fig = out(8, 'correlation_analysis.png', 'results')
plt.savefig(out_fig, dpi=130, bbox_inches='tight')
plt.show()
print(f'Figure saved -> {out_fig}')


# %% [cell 8] Save outputs and print final summary --------------------------
np.savez(out(8, 'correlation_matrices.npz', 'results'),
         pearson_pretrained=pearson_pre,
         pearson_finetuned=pearson_ft,
         spearman_pretrained=spearman_pre,
         spearman_finetuned=spearman_ft,
         radio_features=np.array(radio_features))
summary.to_csv(out(8, 'best_cnn_per_radiomic.csv', 'results'), index=False)
print(f'Matrices  -> {out(8, "correlation_matrices.npz", "results")}')
print(f'Summary   -> {out(8, "best_cnn_per_radiomic.csv", "results")}')

def stats(arr, label):
    a = np.abs(arr).max(axis=1)
    return (f'  {label:18s}: median {np.median(a):.3f}  '
            f'p95 {np.percentile(a,95):.3f}  max {a.max():.3f}  '
            f'(dims with |r|>0.5: {(a>0.5).sum()} / {len(a)})')

print('\n=== Final summary -- max |correlation| per CNN dim ===')
print('Pearson:')
print(stats(pearson_pre, 'Pretrained CNN'))
print(stats(pearson_ft,  'Fine-tuned CNN'))
print('Spearman:')
print(stats(spearman_pre, 'Pretrained CNN'))
print(stats(spearman_ft,  'Fine-tuned CNN'))

print('\n=== Interpretation guide ===')
print('If fine-tuned CNN has many dims with |r| > 0.5 to some radiomic:')
print('  --> CNN learned features that approximate medical biomarkers')
print('      (radiomics-like = medically interpretable)')
print('If fine-tuned has similar |r| to pretrained, or lower:')
print('  --> CNN found shortcuts orthogonal to radiomics')
print('      (still discriminative, but not necessarily medical)')
