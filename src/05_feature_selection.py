"""
05_feature_selection.py
========================
Filter the 38 raw radiomics features to remove redundancy and low-variance
columns. Produces a cleaner subset that is more suitable for clustering and
correlation analysis (where multicollinearity hurts).

Steps:
  1. Z-score standardise all features (for fair variance / correlation comp).
  2. Drop features with near-zero variance after scaling.
  3. Drop one from every highly correlated pair (|Pearson r| > 0.9).
  4. Save the selected feature subset back to CSV.
  5. Visualise the correlation heatmap before/after to confirm the cleanup.

Inputs:
  out(4,'radiomics_raw.csv','features')       (from step 04, ~38 features)

Outputs:
  out(5,'radiomics_selected.csv','features')  one row per sample, ~20-25 features
"""

# %% [cell 1] Imports --------------------------------------------------------
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


# %% [cell 2] Paths ----------------------------------------------------------
from pipeline_config import *

RAW_CSV      = out(4, 'radiomics_raw.csv', 'features')
SELECTED_CSV = out(5, 'radiomics_selected.csv', 'features')
assert RAW_CSV.exists(), 'Run step 04 first.'
print(f'Loading: {RAW_CSV}')


# %% [cell 3] Load + split label and feature columns ------------------------
df = pd.read_csv(RAW_CSV)
LABEL_COLS = ['stem', 'class_id', 'class_name', 'split']
feature_cols = [c for c in df.columns if c not in LABEL_COLS]
print(f'Raw features: {len(feature_cols)}')
print(f'Categories:')
by_class = defaultdict(list)
for f in feature_cols:
    by_class[f.split('_')[0]].append(f)
for cls in sorted(by_class):
    print(f'  {cls:12s}: {len(by_class[cls]):3d}')

X = df[feature_cols].to_numpy()
print(f'\nFeature matrix shape: {X.shape}')


# %% [cell 4] Standardise (z-score) -----------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f'After scaling: mean ~= 0, std ~= 1')
print(f'  mean range: [{X_scaled.mean(axis=0).min():.3e}, '
      f'{X_scaled.mean(axis=0).max():.3e}]')
print(f'  std  range: [{X_scaled.std(axis=0).min():.3f}, '
      f'{X_scaled.std(axis=0).max():.3f}]')


# %% [cell 5] Drop near-zero-variance features ------------------------------
# scaler set std to 1 for all, so use the raw variance to spot constant columns.
raw_var = np.var(X, axis=0)
low_var_mask = raw_var < 1e-6
low_var_cols = [feature_cols[i] for i, m in enumerate(low_var_mask) if m]

if low_var_cols:
    print(f'Dropping {len(low_var_cols)} low-variance features:')
    for c in low_var_cols:
        print(f'  {c}')
    keep_after_var = [c for c in feature_cols if c not in low_var_cols]
else:
    print('No low-variance features to drop.')
    keep_after_var = feature_cols

print(f'Remaining: {len(keep_after_var)}')


# %% [cell 6] Drop one from each highly correlated pair ---------------------
X_after_var = df[keep_after_var].to_numpy()
X_after_var_scaled = StandardScaler().fit_transform(X_after_var)

corr = pd.DataFrame(X_after_var_scaled, columns=keep_after_var).corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))

CORR_THRESHOLD = 0.90

# Greedy: walk columns left-to-right; drop the one with the higher mean
# correlation against the rest (i.e. the more "redundant" one).
to_drop = set()
correlated_pairs = []
for c in upper.columns:
    if c in to_drop:
        continue
    high = upper[c][upper[c] > CORR_THRESHOLD]
    for partner in high.index:
        if partner in to_drop:
            continue
        # decide which to drop based on which has higher avg corr to others
        c_mean = corr[c].drop(c).mean()
        p_mean = corr[partner].drop(partner).mean()
        loser = c if c_mean >= p_mean else partner
        to_drop.add(loser)
        correlated_pairs.append((c, partner, float(upper.at[c, partner]),
                                 'dropped ' + loser))

selected_cols = [c for c in keep_after_var if c not in to_drop]
print(f'CORR_THRESHOLD = {CORR_THRESHOLD}')
print(f'Found {len(correlated_pairs)} correlated pairs')
print(f'Dropped {len(to_drop)} redundant features:')
for c in sorted(to_drop):
    print(f'  {c}')
print(f'\nRemaining selected features: {len(selected_cols)}')


# %% [cell 7] Save selected features ----------------------------------------
selected_df = df[LABEL_COLS + selected_cols].copy()
selected_df.to_csv(SELECTED_CSV, index=False)
print(f'Saved {selected_df.shape} -> {SELECTED_CSV}')

# Summary of what survived by category
print('\nSelected feature counts by category:')
by_class_sel = defaultdict(list)
for f in selected_cols:
    by_class_sel[f.split('_')[0]].append(f)
for cls in sorted(by_class_sel):
    print(f'  {cls:12s}: {len(by_class_sel[cls]):3d}  '
          f'({", ".join(c.split("_", 1)[1] for c in by_class_sel[cls])})')


# %% [cell 8] Visualise correlation heatmap before vs after -----------------
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
sel_corr = pd.DataFrame(X_after_var_scaled, columns=keep_after_var)[selected_cols].corr()

im0 = axes[0].imshow(corr.values, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
axes[0].set_title(f'Before selection ({len(keep_after_var)} features)')
axes[0].set_xticks([]); axes[0].set_yticks([])
fig.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(sel_corr.values, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
axes[1].set_title(f'After selection ({len(selected_cols)} features)')
axes[1].set_xticks(range(len(selected_cols)))
axes[1].set_xticklabels(selected_cols, rotation=90, fontsize=6)
axes[1].set_yticks(range(len(selected_cols)))
axes[1].set_yticklabels(selected_cols, fontsize=6)
fig.colorbar(im1, ax=axes[1])

plt.tight_layout()
plt.show()

# How many off-diagonal correlations exceed threshold after selection?
sel_upper = sel_corr.abs().where(np.triu(np.ones(sel_corr.shape, dtype=bool), k=1))
remaining_high = int((sel_upper > CORR_THRESHOLD).sum().sum())
print(f'Highly-correlated pairs remaining (|r| > {CORR_THRESHOLD}): {remaining_high}')
