"""
08b_radiomic_category_breakdown.py
==================================
Extends §3.8 correlation analysis (08_correlation_analysis.py) by partitioning
the 19 selected radiomic features into three medically meaningful categories
and asking, for each:

    "How much of the fine-tuned CNN feature space aligns with THIS particular
     family of radiomic concept?"

Categories (auto-detected by column-name prefix):
  - First-order intensity   (firstorder_*)
  - GLCM texture            (glcm_*)
  - Shape 2D                (shape2D_*)

For each (category, CNN-variant) combination we compute:
  - per_dim_max  = for each CNN dim, max |Spearman r| against any radiomic in
                   THIS category  (length = n_CNN_dims)
  - median(per_dim_max)
  - max(per_dim_max)
  - fraction(per_dim_max > 0.5)

500 bootstrap resamples of the 920 val+test samples give 95% CIs.

This answers the iMIMIC-relevant question:
  "Which family of clinical/radiomic concept does the fine-tuned CNN encode
   most strongly, and which is weakly captured?"

Inputs   (same as 08_correlation_analysis):
  out(3,'cnn_pretrained.npy','features')
  out(3,'cnn_finetuned.npy','features')
  out(5,'radiomics_selected.csv','features')
  out(3,'labels.csv','features')

Outputs:
  out(8,'radiomic_category_breakdown.csv','results')
  out(8,'radiomic_category_breakdown.png','results')  (3-panel figure)
  out(8,'radiomic_category_breakdown.txt','results')  (human-readable summary)
"""

# %% [cell 1] Imports --------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from tqdm.auto import tqdm


# %% [cell 2] Paths and constants -------------------------------------------
from pipeline_config import *

N_BOOT = 500
SEED   = 42
rng    = np.random.default_rng(SEED)

CATEGORIES = [
    ('firstorder', 'First-order intensity'),
    ('glcm',       'GLCM texture'),
    ('shape2D',    'Shape 2D'),
]


# %% [cell 3] Load + align (same val+test set as §3.8) ----------------------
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
N         = len(analysis)
n_dim     = cnn_ft_a.shape[1]

print(f'Samples (val + test): {N}')
print(f'CNN dims            : {n_dim}')
print(f'Total radiomics     : {len(radio_features)}')


# %% [cell 4] Group radiomics by category-prefix ----------------------------
category_idx = {}
for prefix, label in CATEGORIES:
    idx = [i for i, name in enumerate(radio_features)
           if name.lower().startswith(prefix.lower())]
    category_idx[label] = idx
    members = [radio_features[i] for i in idx]
    print(f'  {label:<25} n={len(idx):>2}  -> {members}')

uncategorized = [name for name in radio_features
                 if not any(name.lower().startswith(p.lower())
                            for p, _ in CATEGORIES)]
if uncategorized:
    print(f'  [warn] uncategorized features: {uncategorized}')


# %% [cell 5] Spearman correlation helpers (same as 10_bootstrap_ci) --------
def pearson_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Xz = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    Yz = (Y - Y.mean(axis=0)) / (Y.std(axis=0) + 1e-12)
    return (Xz.T @ Yz) / X.shape[0]


def spearman_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Xr = np.apply_along_axis(rankdata, 0, X)
    Yr = np.apply_along_axis(rankdata, 0, Y)
    return pearson_corr(Xr, Yr)


def per_dim_stats(cnn_mat: np.ndarray, radio_subset: np.ndarray) -> dict:
    """For each CNN dim, find max |r| against any radiomic in this subset.
    Return summary stats of that per-dim distribution."""
    M = np.abs(spearman_corr(cnn_mat, radio_subset))   # (n_dims, n_radio_sub)
    per_dim_max = M.max(axis=1)                        # (n_dims,)
    return {
        'median_max_r':  float(np.median(per_dim_max)),
        'max_max_r':     float(per_dim_max.max()),
        'frac_above_05': float((per_dim_max > 0.5).mean()),
        'frac_above_03': float((per_dim_max > 0.3).mean()),
    }


def bootstrap_ci(values: np.ndarray, ci: float = 0.95):
    alpha = (1 - ci) / 2
    return (float(np.percentile(values, 100 * alpha)),
            float(np.percentile(values, 100 * (1 - alpha))))


# %% [cell 6] Per-category point estimate + bootstrap CI --------------------
print('\n=== Per-category alignment (point + 500-boot 95% CI) ===')

records = []
for cnn_name, cnn_mat in [('Pretrained', cnn_pre_a),
                          ('Fine-tuned', cnn_ft_a)]:
    print(f'\n--- {cnn_name} CNN ---')
    for label, idx in category_idx.items():
        if not idx:
            continue
        radio_sub = radio_a[:, idx]
        point = per_dim_stats(cnn_mat, radio_sub)

        boot = {k: np.empty(N_BOOT) for k in
                ('median_max_r', 'max_max_r', 'frac_above_05', 'frac_above_03')}
        for b in tqdm(range(N_BOOT), desc=f'{cnn_name} / {label}', leave=False):
            ridx = rng.integers(0, N, size=N)
            stats = per_dim_stats(cnn_mat[ridx], radio_sub[ridx])
            for k, v in stats.items():
                boot[k][b] = v

        ci = {k: bootstrap_ci(boot[k]) for k in boot}
        rec = {
            'cnn':                 cnn_name,
            'category':            label,
            'n_radiomics':         len(idx),
            'median_max_r':        round(point['median_max_r'], 4),
            'median_ci_lo':        round(ci['median_max_r'][0], 4),
            'median_ci_hi':        round(ci['median_max_r'][1], 4),
            'max_max_r':           round(point['max_max_r'], 4),
            'max_ci_lo':           round(ci['max_max_r'][0], 4),
            'max_ci_hi':           round(ci['max_max_r'][1], 4),
            'frac_above_05':       round(point['frac_above_05'], 4),
            'frac05_ci_lo':        round(ci['frac_above_05'][0], 4),
            'frac05_ci_hi':        round(ci['frac_above_05'][1], 4),
            'frac_above_03':       round(point['frac_above_03'], 4),
            'frac03_ci_lo':        round(ci['frac_above_03'][0], 4),
            'frac03_ci_hi':        round(ci['frac_above_03'][1], 4),
        }
        records.append(rec)
        print(f'  {label:<25}  '
              f'median |r|={point["median_max_r"]:.3f} '
              f'[{ci["median_max_r"][0]:.3f}, {ci["median_max_r"][1]:.3f}]   '
              f'frac>0.5={point["frac_above_05"]*100:5.2f}% '
              f'[{ci["frac_above_05"][0]*100:5.2f}, {ci["frac_above_05"][1]*100:5.2f}]')


# %% [cell 7] Save CSV ------------------------------------------------------
out_df = pd.DataFrame(records)
csv_path = out(8, 'radiomic_category_breakdown.csv', 'results')
out_df.to_csv(csv_path, index=False)
print(f'\nSaved -> {csv_path}')


# %% [cell 8] 3-panel figure ------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

cat_labels = [c[1] for c in CATEGORIES]
pre_recs = {r['category']: r for r in records if r['cnn'] == 'Pretrained'}
ft_recs  = {r['category']: r for r in records if r['cnn'] == 'Fine-tuned'}

x = np.arange(len(cat_labels))
width = 0.36

# panel (a) — median |r|
pre_med = [pre_recs[c]['median_max_r'] for c in cat_labels]
ft_med  = [ft_recs[c] ['median_max_r'] for c in cat_labels]
pre_err = [[pre_recs[c]['median_max_r'] - pre_recs[c]['median_ci_lo'] for c in cat_labels],
           [pre_recs[c]['median_ci_hi'] - pre_recs[c]['median_max_r'] for c in cat_labels]]
ft_err  = [[ft_recs[c]['median_max_r'] - ft_recs[c]['median_ci_lo']  for c in cat_labels],
           [ft_recs[c]['median_ci_hi']  - ft_recs[c]['median_max_r']  for c in cat_labels]]
axes[0].bar(x - width/2, pre_med, width, yerr=pre_err, label='Pretrained',
            color='#888888', capsize=4, edgecolor='black', linewidth=0.6)
axes[0].bar(x + width/2, ft_med,  width, yerr=ft_err,  label='Fine-tuned',
            color='#c0392b', capsize=4, edgecolor='black', linewidth=0.6)
axes[0].set_xticks(x); axes[0].set_xticklabels(cat_labels, rotation=15, ha='right')
axes[0].set_ylabel('median  per-dim max |Spearman r|')
axes[0].set_title('(a) Median alignment per category')
axes[0].set_ylim(0, max(ft_med) * 1.4)
axes[0].legend(loc='upper right', frameon=False)
axes[0].grid(axis='y', alpha=0.3)

# panel (b) — fraction of CNN dims with |r| > 0.5
pre_fr = [pre_recs[c]['frac_above_05'] * 100 for c in cat_labels]
ft_fr  = [ft_recs[c] ['frac_above_05'] * 100 for c in cat_labels]
pre_e  = [[(pre_recs[c]['frac_above_05'] - pre_recs[c]['frac05_ci_lo']) * 100 for c in cat_labels],
          [(pre_recs[c]['frac05_ci_hi'] - pre_recs[c]['frac_above_05']) * 100 for c in cat_labels]]
ft_e   = [[(ft_recs[c]['frac_above_05']  - ft_recs[c]['frac05_ci_lo'])  * 100 for c in cat_labels],
          [(ft_recs[c]['frac05_ci_hi']  - ft_recs[c]['frac_above_05'])  * 100 for c in cat_labels]]
axes[1].bar(x - width/2, pre_fr, width, yerr=pre_e, label='Pretrained',
            color='#888888', capsize=4, edgecolor='black', linewidth=0.6)
axes[1].bar(x + width/2, ft_fr,  width, yerr=ft_e,  label='Fine-tuned',
            color='#c0392b', capsize=4, edgecolor='black', linewidth=0.6)
axes[1].set_xticks(x); axes[1].set_xticklabels(cat_labels, rotation=15, ha='right')
axes[1].set_ylabel('% of CNN dims with |r| > 0.5')
axes[1].set_title('(b) Strong-alignment ratio per category')
axes[1].legend(loc='upper right', frameon=False)
axes[1].grid(axis='y', alpha=0.3)

# panel (c) — max |r| (peak alignment)
pre_mx = [pre_recs[c]['max_max_r'] for c in cat_labels]
ft_mx  = [ft_recs[c] ['max_max_r'] for c in cat_labels]
pre_em = [[pre_recs[c]['max_max_r'] - pre_recs[c]['max_ci_lo'] for c in cat_labels],
          [pre_recs[c]['max_ci_hi'] - pre_recs[c]['max_max_r'] for c in cat_labels]]
ft_em  = [[ft_recs[c]['max_max_r']  - ft_recs[c]['max_ci_lo']  for c in cat_labels],
          [ft_recs[c]['max_ci_hi']  - ft_recs[c]['max_max_r']  for c in cat_labels]]
axes[2].bar(x - width/2, pre_mx, width, yerr=pre_em, label='Pretrained',
            color='#888888', capsize=4, edgecolor='black', linewidth=0.6)
axes[2].bar(x + width/2, ft_mx,  width, yerr=ft_em,  label='Fine-tuned',
            color='#c0392b', capsize=4, edgecolor='black', linewidth=0.6)
axes[2].set_xticks(x); axes[2].set_xticklabels(cat_labels, rotation=15, ha='right')
axes[2].set_ylabel('max  per-dim max |Spearman r|')
axes[2].set_title('(c) Peak alignment per category')
axes[2].set_ylim(0, 1.0)
axes[2].legend(loc='upper right', frameon=False)
axes[2].grid(axis='y', alpha=0.3)

plt.suptitle(
    'Per-category CNN ↔ radiomic alignment '
    '(val + test, n = {}, {} bootstrap CI)'.format(N, N_BOOT),
    y=1.02, fontsize=12)
plt.tight_layout()
fig_path = out(8, 'radiomic_category_breakdown.png', 'results')
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved -> {fig_path}')


# %% [cell 9] Human-readable summary ----------------------------------------
lines = []
lines.append('Radiomic-category alignment breakdown')
lines.append('=' * 60)
lines.append(f'Samples (val + test) : {N}')
lines.append(f'CNN dims             : {n_dim}')
lines.append(f'Bootstrap iterations : {N_BOOT}')
lines.append('')
lines.append('Categories detected:')
for label, idx in category_idx.items():
    members = [radio_features[i] for i in idx]
    lines.append(f'  {label:<25}  n={len(idx):>2}')
    for m in members:
        lines.append(f'      - {m}')
lines.append('')
lines.append(f'{"CNN":<12}{"Category":<25}{"med|r|":>8}{"  [95% CI]":<18}'
             f'{"frac>0.5":>10}{"  [95% CI]":<18}')
lines.append('-' * 100)
for r in records:
    lines.append(
        f'{r["cnn"]:<12}{r["category"]:<25}'
        f'{r["median_max_r"]:>8.3f}'
        f'  [{r["median_ci_lo"]:.3f},{r["median_ci_hi"]:.3f}]'
        f'{r["frac_above_05"]*100:>9.2f}%'
        f'  [{r["frac05_ci_lo"]*100:.2f}%,{r["frac05_ci_hi"]*100:.2f}%]'
    )
lines.append('')

# headline takeaway
lines.append('Headline interpretation:')
ft_only = [r for r in records if r['cnn'] == 'Fine-tuned']
ft_sorted = sorted(ft_only, key=lambda r: -r['frac_above_05'])
lines.append('  Fine-tuned CNN aligns most strongly with:')
for r in ft_sorted:
    lines.append(f'    - {r["category"]:<25} '
                 f'(frac>0.5 = {r["frac_above_05"]*100:.2f}%, '
                 f'median |r| = {r["median_max_r"]:.3f})')

txt_path = out(8, 'radiomic_category_breakdown.txt', 'results')
with open(txt_path, 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(lines))
print(f'Saved -> {txt_path}')

print('\n=== Done ===')
