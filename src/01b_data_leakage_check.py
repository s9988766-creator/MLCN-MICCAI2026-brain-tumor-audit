# -*- coding: utf-8 -*-
"""
01b_data_leakage_check.py
=========================
Run this RIGHT AFTER 01_preprocess.py (and BEFORE 02_train_cnn.py).

Verify whether the dataset has potential data leakage between train / valid /
test splits. The pkdarabi dataset on Kaggle is a Roboflow-repackaged version
of an underlying brain tumor MRI collection (likely Figshare's 233-patient
dataset). Roboflow filename format:

    <original_id>_jpg.rf.<augmentation_hash>.jpg

If the *same* <original_id> appears in multiple splits, that means
augmentations of the same original slice (potentially the same patient's
same scan) are being used for both training and testing -- a textbook
data-leakage problem that inflates test accuracy.

This script:
  1. Extracts the original_id prefix from every filename in train / valid / test
  2. Counts how many original IDs appear in 1, 2, or 3 splits
  3. Reports the breakdown and lists worst offenders
  4. Writes a CSV summary for the report's §4.4 limitations discussion

Inputs:
  processed/01_split.csv                   out(1,'split.csv','processed')  (ORIGINAL leaky split)

Outputs:
  results/01_data_leakage_check.csv        out(1,'data_leakage_check.csv','results')
  results/01_data_leakage_summary.txt      out(1,'data_leakage_summary.txt','results')
"""

# %% [cell 1] Imports --------------------------------------------------------
from pipeline_config import *          # PROJECT, PROCESSED, RESULTS, out()
import re
import pandas as pd
from collections import Counter


# %% [cell 2] Paths ---------------------------------------------------------
# This step documents the ORIGINAL (leaky) split produced by step 01, so it
# reads out(1,'split.csv','processed') -- NOT the patient-disjoint split.
SPLIT_CSV = out(1, 'split.csv', 'processed')


# %% [cell 3] Load split.csv and extract filename prefix --------------------
df = pd.read_csv(SPLIT_CSV)
print(f'Total samples: {len(df)}')
print(f'Splits found: {df["split"].value_counts().to_dict()}')

# Roboflow's naming pattern: <prefix>_jpg.rf.<hash>
# e.g.  "2018_jpg.rf.c28912311bc70a5721dfe17e04230b1b"
#       prefix = "2018"
def extract_prefix(stem: str) -> str:
    """Return the original ID before _jpg.rf. (or the whole stem if no match)."""
    m = re.match(r'^([^_]+)_jpg\.rf\.', stem)
    return m.group(1) if m else stem

df['prefix'] = df['stem'].apply(extract_prefix)
print(f'\nUnique original IDs (prefixes): {df["prefix"].nunique()}')
print(f'Average augmentations per ID:     '
      f'{len(df) / df["prefix"].nunique():.2f}')


# %% [cell 4] Build per-prefix split occurrence table -----------------------
# For each unique prefix, list which splits it appears in
prefix_splits = df.groupby('prefix')['split'].apply(set).reset_index()
prefix_splits['n_splits'] = prefix_splits['split'].apply(len)
prefix_splits['split_list'] = prefix_splits['split'].apply(
    lambda s: '|'.join(sorted(s)))
prefix_counts = df.groupby('prefix').size().rename('n_samples')
prefix_splits = prefix_splits.merge(prefix_counts, on='prefix')

# Per-prefix breakdown by split
crosstab = pd.crosstab(df['prefix'], df['split']).reset_index()
prefix_splits = prefix_splits.merge(crosstab, on='prefix', how='left')


# %% [cell 5] Summary by leakage level --------------------------------------
print('\n=== Leakage breakdown by number of splits a prefix appears in ===')
breakdown = prefix_splits['n_splits'].value_counts().sort_index()
total_prefixes = prefix_splits.shape[0]
for n, c in breakdown.items():
    severity = {1: 'OK', 2: 'WARNING', 3: 'CRITICAL'}[n]
    print(f'  {n} split(s):  {c:>5} prefixes  ({100*c/total_prefixes:.1f}%)  '
          f'[{severity}]')

# Also count affected samples (not just prefixes)
n_leaked_samples = df[df['prefix'].isin(
    prefix_splits.loc[prefix_splits['n_splits'] >= 2, 'prefix']
)].shape[0]
print(f'\nSamples in leaked prefixes (>= 2 splits): '
      f'{n_leaked_samples} / {len(df)} ({100*n_leaked_samples/len(df):.1f}%)')


# %% [cell 6] Show worst offenders ------------------------------------------
print('\n=== Top 10 prefixes appearing in most splits (or most augmentations) ===')
worst = prefix_splits.sort_values(
    ['n_splits', 'n_samples'], ascending=[False, False]).head(10)
print(worst[['prefix', 'n_splits', 'n_samples', 'split_list',
             'train', 'valid', 'test']].to_string(index=False))


# %% [cell 7] Save results --------------------------------------------------
csv_path = out(1, 'data_leakage_check.csv', 'results')
prefix_splits[['prefix', 'n_splits', 'n_samples', 'split_list',
               'train', 'valid', 'test']].to_csv(csv_path, index=False)
print(f'\nSaved per-prefix CSV -> {csv_path}')

txt_path = out(1, 'data_leakage_summary.txt', 'results')
with open(txt_path, 'w', encoding='utf-8') as f:
    f.write('Data Leakage Check Report\n')
    f.write('=' * 60 + '\n\n')
    f.write(f'Total samples:           {len(df)}\n')
    f.write(f'Unique original IDs:     {df["prefix"].nunique()}\n')
    f.write(f'Avg augmentations / ID:  '
            f'{len(df) / df["prefix"].nunique():.2f}\n\n')

    f.write('Per-prefix split occurrence:\n')
    for n, c in breakdown.items():
        severity = {1: 'OK', 2: 'WARNING', 3: 'CRITICAL'}[n]
        f.write(f'  {n} split(s):  {c:>5} prefixes  '
                f'({100*c/total_prefixes:.1f}%)  [{severity}]\n')

    f.write(f'\nSamples in leaked prefixes (>= 2 splits): '
            f'{n_leaked_samples} / {len(df)} '
            f'({100*n_leaked_samples/len(df):.1f}%)\n')
    f.write(f'\nInterpretation:\n')

    pct = 100 * n_leaked_samples / len(df)
    if pct == 0:
        f.write('  PASS - No prefix appears in multiple splits. The dataset is\n'
                '  cleanly partitioned at the original-slice level.\n')
    elif pct < 5:
        f.write(f'  MILD - Only {pct:.1f}% of samples are in cross-split\n'
                '  prefixes. Roboflow augmentation leakage is minor.\n')
    else:
        f.write(f'  CONCERN - {pct:.1f}% of samples share a prefix across\n'
                '  splits. This means Roboflow augmented copies of the same\n'
                '  original slice are split across train/val/test, which is\n'
                '  a textbook source of test-accuracy inflation. The actual\n'
                '  generalization performance is likely lower than reported.\n')

    f.write('\nFurther limitation:\n')
    f.write('  Even if no prefix collision is detected, this only verifies\n'
            '  slice-level uniqueness. The underlying dataset (likely Figshare\n'
            '  Cheng 2017, 233 patients) has multiple slices per patient, but\n'
            '  Roboflow does not expose patient-IDs, so PATIENT-LEVEL leakage\n'
            '  cannot be ruled out without re-acquiring the original dataset.\n')

print(f'Saved summary text  -> {txt_path}\n')


# %% [cell 8] Final verdict to print ----------------------------------------
print('\n=== VERDICT ===')
if breakdown.get(2, 0) + breakdown.get(3, 0) == 0:
    print('PASS: No augmentation-level leakage detected.')
    print('  However, patient-level leakage cannot be ruled out without')
    print('  access to original patient-IDs (Roboflow does not expose them).')
else:
    n_leak = breakdown.get(2, 0) + breakdown.get(3, 0)
    print(f'CONCERN: {n_leak} prefixes ({100*n_leak/total_prefixes:.1f}%) '
          f'appear across multiple splits.')
    print(f'  Affecting {n_leaked_samples} / {len(df)} samples '
          f'({100*n_leaked_samples/len(df):.1f}%).')
    print('  This should be discussed transparently in the report\'s '
          'limitations section.')
