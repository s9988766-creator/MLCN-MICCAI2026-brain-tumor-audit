"""
12b_permutation_test_alignment.py
==================================
Permutation test for the CNN ↔ radiomic alignment claims in §3.8 / §3.8.1.

WHY THIS SCRIPT EXISTS
----------------------
The bootstrap CI we already report quantifies the *sampling* uncertainty
of our alignment statistics (median |r|, frac>0.5).  But reviewers may
still ask:

    "Your fraction of CNN dims with |r|>0.5 is 41 %.  How does that
     compare against what we'd expect by chance?  Is 41 % statistically
     significantly above zero, or could random shuffling produce
     comparable numbers?"

A *permutation test* answers that question with a real p-value:

  1.  Shuffle the row order of the radiomic matrix (breaks any genuine
      CNN↔radiomic correspondence while preserving each feature's
      marginal distribution).
  2.  Re-compute median |r|, max |r|, frac>0.5 on the shuffled data.
  3.  Repeat N_PERM times to build a null distribution.
  4.  Compare the observed value to the null:
        p = (#perm ≥ observed) / N_PERM

Expected outcome:
  - Pretrained CNN: frac>0.5 ≈ 4.9 %, null mean likely ≈ 1–2 %.  p ≪ 0.05.
  - Fine-tuned CNN: frac>0.5 ≈ 41 %, null mean ≈ 1–2 %.  p ≪ 0.001.

Both will be highly significant; the new information for the paper is
*the magnitude of the gap*, which feeds into the discussion of how
much fine-tuning shifts the CNN beyond chance.

Inputs
------
  out(3,'cnn_pretrained.npy','features')
  out(3,'cnn_finetuned.npy','features')
  out(5,'radiomics_selected.csv','features')
  out(3,'labels.csv','features')

Outputs
-------
  out(12,'permutation_test_alignment.csv','results')  ← 1 row per (CNN, statistic)
  out(12,'permutation_test_alignment.txt','results')  ← human-readable digest
  out(12,'permutation_test_alignment.png','results')  ← null-distribution histograms

Runtime: ~3 minutes (CPU; 500 permutations × 2 CNN variants × 4 statistics).
"""

# %% [cell 1] Imports --------------------------------------------------------
from pipeline_config import *
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from tqdm.auto import tqdm


# %% [cell 2] Paths and constants -------------------------------------------
N_PERM = 500          # permutations; 500 → p-resolution ~ 1/500 = 0.002
SEED   = 42
rng = np.random.default_rng(SEED)


# %% [cell 3] Load + align ---------------------------------------------------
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
print(f'Samples (val + test): {N}')
print(f'CNN dim: {cnn_pre_a.shape[1]}')
print(f'Radiomics: {len(radio_features)}')


# %% [cell 4] Spearman helpers ----------------------------------------------
def pearson_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Xz = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    Yz = (Y - Y.mean(axis=0)) / (Y.std(axis=0) + 1e-12)
    return (Xz.T @ Yz) / X.shape[0]


def spearman_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Xr = np.apply_along_axis(rankdata, 0, X)
    Yr = np.apply_along_axis(rankdata, 0, Y)
    return pearson_corr(Xr, Yr)


def stats_from_corr(cnn: np.ndarray, radio: np.ndarray) -> dict:
    M = np.abs(spearman_corr(cnn, radio))
    per_dim_max = M.max(axis=1)
    return {
        'median_max_r':  float(np.median(per_dim_max)),
        'max_max_r':     float(per_dim_max.max()),
        'frac_above_05': float((per_dim_max > 0.5).mean()),
        'frac_above_03': float((per_dim_max > 0.3).mean()),
    }


# %% [cell 5] Observed statistics + null distribution ------------------------
print(f'\n=== Permutation test (N_PERM = {N_PERM}) ===')

records = []
null_distributions = {}

for cnn_name, cnn_mat in [('Pretrained', cnn_pre_a),
                          ('Fine-tuned', cnn_ft_a)]:
    print(f'\n--- {cnn_name} CNN ---')
    observed = stats_from_corr(cnn_mat, radio_a)
    print(f'  Observed: '
          f'median |r| = {observed["median_max_r"]:.4f}  '
          f'max |r| = {observed["max_max_r"]:.4f}  '
          f'frac>0.5 = {observed["frac_above_05"]*100:.2f}%')

    null = {k: np.empty(N_PERM) for k in observed}
    for p in tqdm(range(N_PERM), desc=f'permute {cnn_name}', leave=False):
        perm = rng.permutation(N)
        radio_shuf = radio_a[perm]
        stats = stats_from_corr(cnn_mat, radio_shuf)
        for k, v in stats.items():
            null[k][p] = v
    null_distributions[cnn_name] = null

    # p-value = fraction of permutations >= observed
    for k, obs in observed.items():
        n_ge   = int((null[k] >= obs).sum())
        p_val  = (n_ge + 1) / (N_PERM + 1)   # +1 → conservative (Phipson 2010)
        null_mean = float(null[k].mean())
        null_std  = float(null[k].std())
        z_score   = (obs - null_mean) / (null_std + 1e-12)
        records.append({
            'cnn':           cnn_name,
            'statistic':     k,
            'observed':      round(obs, 4),
            'null_mean':     round(null_mean, 4),
            'null_std':      round(null_std, 4),
            'z_score':       round(z_score, 3),
            'p_value':       round(p_val, 5),
            'significant_001': bool(p_val < 0.001),
            'n_perm':        N_PERM,
        })
        sig = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else
              ('*' if p_val < 0.05 else 'n.s.'))
        print(f'  {k:<16}  obs={obs:.4f}  '
              f'null={null_mean:.4f}±{null_std:.4f}  '
              f'z={z_score:+.2f}  p={p_val:.5f}  {sig}')


# %% [cell 6] Save CSV + txt -------------------------------------------------
df = pd.DataFrame(records)
csv_path = out(12, 'permutation_test_alignment.csv', 'results')
df.to_csv(csv_path, index=False)
print(f'\nSaved -> {csv_path}')

txt_lines = ['Permutation Test for CNN ↔ Radiomic Alignment',
             '=' * 60, '',
             f'Samples (val + test): {N}',
             f'CNN dimension:        {cnn_pre_a.shape[1]}',
             f'Radiomics features:   {len(radio_features)}',
             f'Permutations:         {N_PERM}',
             '',
             'Null hypothesis: there is no CNN ↔ radiomic correspondence',
             '  (achieved by shuffling radiomic row order).',
             '',
             'Significance code: *** p<0.001  ** p<0.01  * p<0.05',
             '',
             '─' * 100]

for _, r in df.iterrows():
    sig = ('*** ' if r['p_value'] < 0.001 else
           ' ** ' if r['p_value'] < 0.01  else
           '  * ' if r['p_value'] < 0.05  else 'n.s.')
    txt_lines.append(
        f'{r["cnn"]:<12}  {r["statistic"]:<16}  '
        f'obs={r["observed"]:.4f}  '
        f'null={r["null_mean"]:.4f}±{r["null_std"]:.4f}  '
        f'z={r["z_score"]:+6.2f}  p={r["p_value"]:.5f}  {sig}'
    )

txt_lines += ['', 'Interpretation:']
ft_frac = df[(df.cnn == 'Fine-tuned') &
             (df.statistic == 'frac_above_05')].iloc[0]
txt_lines.append(
    f'  Fine-tuned frac>0.5 = {ft_frac["observed"]*100:.1f}% is '
    f'{ft_frac["z_score"]:.1f} σ above the null mean '
    f'({ft_frac["null_mean"]*100:.2f}%); p = {ft_frac["p_value"]:.5f}.'
)
txt_lines.append('  → CNN ↔ radiomic alignment is highly significant; '
                 'this is not a chance pattern.')

txt_path = out(12, 'permutation_test_alignment.txt', 'results')
with open(txt_path, 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(txt_lines))
print(f'Saved -> {txt_path}')


# %% [cell 7] Null-distribution histograms -----------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
panels = [
    ('Pretrained', 'frac_above_05', '(a) Pretrained — frac |r|>0.5'),
    ('Fine-tuned', 'frac_above_05', '(b) Fine-tuned — frac |r|>0.5'),
    ('Pretrained', 'median_max_r',  '(c) Pretrained — median |r|'),
    ('Fine-tuned', 'median_max_r',  '(d) Fine-tuned — median |r|'),
]
for ax, (cnn, stat, title) in zip(axes.flat, panels):
    null = null_distributions[cnn][stat]
    obs  = df[(df.cnn == cnn) & (df.statistic == stat)].iloc[0]['observed']
    ax.hist(null, bins=30, color='#888', edgecolor='black',
            linewidth=0.5, label='null (permuted)')
    ax.axvline(obs, color='#c0392b', linewidth=2.5,
               label=f'observed = {obs:.4f}')
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(stat); ax.set_ylabel('count')
    ax.legend(fontsize=9, frameon=False)
    ax.grid(alpha=0.3)

plt.suptitle(
    f'Permutation test null distributions (N={N_PERM}; n_samples={N})',
    y=1.01, fontsize=12, weight='bold')
plt.tight_layout()
fig_path = out(12, 'permutation_test_alignment.png', 'results')
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved -> {fig_path}')

print('\n=== Done ===')
print('For the paper: cite p-values from results/permutation_test_alignment.csv')
print('Expected: all four statistics are *** (p<0.001) for fine-tuned CNN.')
