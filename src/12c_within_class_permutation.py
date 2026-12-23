# -*- coding: utf-8 -*-
r"""
12c_within_class_permutation.py
===============================
Class-conditional (within-class) permutation test for the CNN <-> radiomic
alignment claim.  Successor to `12b_permutation_test_alignment.py`.

WHY THIS SCRIPT EXISTS
----------------------
All three MLCN reviewers (BQZm, xbjp, KVGn) independently raised the same
objection: the CNN and the radiomic descriptors are *both* informative about
the same three diagnostic labels, and the network was trained on exactly those
labels.  So a high CNN<->radiomic alignment may be nothing more than "both
sides encode the class", not evidence of a genuine radiomic semantics.
The camera-ready concedes the point in Section 3.3 and defers the fix.

`12b` cannot answer it.  Its null shuffles the radiomic row order *globally*,
which destroys the CNN<->radiomic pairing AND the class structure at the same
time.  Rejecting that null only shows "alignment is not random" -- the weakest
possible claim, and not the one under dispute.

This script fixes the null (and, in the strictest condition, the statistic):

  A. fold_null            adjust=none  | permute within fold, across classes
     -> the per-fold analogue of 12b's null.  Reference point only; it does
        NOT address the label confound.

  B. within_class_null    adjust=none  | permute within fold x diagnosis
     -> class structure survives into the null, so the null mean is the
        alignment the labels alone can manufacture.  Observed must beat THAT.

  C. diagnosis_adjusted   adjust=class | permute within fold x diagnosis
     -> both rank matrices are class-mean-centred first, so the statistic
        itself becomes the partial Spearman correlation controlling for
        diagnosis.  The between-class component is removed from the observed
        value, not merely from the null.  Strictest test.

Condition C decides the journal paper's thesis:
  survives  -> "the CNN encodes radiomic structure beyond the label"
  collapses -> "the apparent semantic alignment is label-driven", which is a
               publishable methodological warning, but a different paper.

PROTOCOL: PER-FOLD, THEN AVERAGED  (do not pool!)
-------------------------------------------------
Paper Section 2.4: "Because each fold produces an independently fine-tuned
feature space, analyses involving individual representation dimensions
(Modules I and II) are performed separately within each held-out fold and
averaged across folds."

This matters more than it looks.  Pooling all 3,062 OOF rows into one
correlation matrix mixes five mutually incompatible 2048-d bases and collapses
the statistic (rho_0.5 = 1.8 %, cf. results/oof_correlation_summary.csv),
whereas the per-fold protocol the paper actually reports gives 24.5 +/- 6.5 %.
Every statistic here is therefore computed inside a fold and averaged over the
five folds, and every permutation is likewise drawn inside a fold.

WHAT CHANGED vs 12b
-------------------
1. Sample:  993 (single-split val+test)  ->  3,062 out-of-fold, matching the
   96.46 +/- 1.39 % accuracy the paper reports.
2. Protocol: single pooled correlation -> per-fold, averaged across folds.
3. Null:    global row shuffle -> stratified (within-class) row shuffle, and
   the null is built on the *fold-averaged* statistic, so the p-value applies
   to the number that appears in the paper.
4. Statistic: adds the diagnosis-adjusted (partial-Spearman) variant.
5. Speed:   ranks are computed once per fold and *permuted*, since
   rank(P x) = P rank(x) and column z-scores are invariant to row permutation.
   Each permutation is then five small matmuls.

SANITY CHECK
------------
Condition A's observed values should reproduce the paper's Table 2 headline
(pretrained rho_0.5 = 5.6 +/- 1.7 %, fine-tuned 24.5 +/- 6.5 %; median 0.22 ->
0.40).  The script prints a PASS/FAIL line for this.  If it fails, something
upstream changed and the permutation numbers should not be trusted.

CAVEAT ON THE RADIOMIC FEATURE SET
----------------------------------
`05_radiomics_selected.csv` was selected once over the whole descriptor matrix
(transductive; disclosed in the camera-ready as a mild optimistic bias).  The
permutation test is still internally valid -- observed and null share the same
feature set -- but the number reported in the journal paper should come from a
fold-internal refit.  Run this now for the *direction* of the answer; re-run
after the selection is fixed for the number that goes in the table.

Inputs  (all already on disk; no retraining, no GPU)
------
  features/oof_cnn_pretrained.npy    (N x 2048)
  features/oof_cnn_finetuned.npy     (N x 2048, each row from its held-out fold)
  features/oof_labels.csv            (stem, class_id, class_name, fold)
  features/05_radiomics_selected.csv (stem + 19 radiomic descriptors)

Outputs
-------
  results/12c_within_class_permutation.csv        one row per (cnn, condition, statistic)
  results/12c_within_class_permutation_perfold.csv   observed value in each fold
  results/12c_within_class_permutation.txt        human-readable digest
  results/12c_within_class_permutation_frac05.png null distributions, rho_0.5
  results/12c_within_class_permutation_median.png null distributions, median |r|

Usage
-----
  python 12c_within_class_permutation.py                  # defaults (1000 perms)
  python 12c_within_class_permutation.py --n-perm 2000    # finer p-values
  python 12c_within_class_permutation.py --project "D:\...\pipeline_local"
"""

# %% [cell 1] Imports --------------------------------------------------------
from pipeline_config import *          # PROJECT, FEATURES, RESULTS, out()
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import rankdata


# %% [cell 2] Arguments ------------------------------------------------------
ap = argparse.ArgumentParser(
    description='Class-conditional permutation test for CNN-radiomic alignment.')
ap.add_argument('--n-perm', type=int, default=1000,
                help='permutations per condition (p resolution = 1/(n+1))')
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--project', type=Path, default=None,
                help='override pipeline_config.PROJECT (the pipeline_local dir)')
args = ap.parse_args()

if args.project is not None:                     # keep the script runnable
    FEATURES = args.project / 'features'         # after the project is moved
    RESULTS = args.project / 'results'
    RESULTS.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(args.seed)
META_COLS = ('stem', 'class_id', 'class_name', 'split', 'fold', 'row_idx')
STATS = ('median_max_r', 'max_max_r', 'frac_above_05', 'frac_above_03')

# Paper Table 2, "Overall (19)" row -- reference for the sanity check in cell 7.
# `critical` marks the values the permutation conclusion actually rests on; a
# mismatch there invalidates the run, a mismatch elsewhere is only a warning.
#   (cnn, statistic): (paper value, critical?)
PAPER_REF = {('Pretrained', 'frac_above_05'): (0.056, True),
             ('Fine-tuned', 'frac_above_05'): (0.245, True),
             ('Fine-tuned', 'median_max_r'): (0.40, True),
             # Known discrepancy: the script gets 0.2436 here. Table 2's
             # "Overall" row is written to 2 dp while its family rows use 3 dp,
             # and 0.22 matches none of the three ways this can be computed
             # (per-fold averaged 0.2436 / pooled OOF 0.2268 / single-split
             # 0.2469). Nothing in Modules I-III depends on this cell, but it
             # should be re-derived before the journal version reuses Table 2.
             ('Pretrained', 'median_max_r'): (0.22, False)}


# %% [cell 3] Load OOF features + radiomics ----------------------------------
lbl = pd.read_csv(FEATURES / 'oof_labels.csv')
cnn_pre = np.load(FEATURES / 'oof_cnn_pretrained.npy')
cnn_ft = np.load(FEATURES / 'oof_cnn_finetuned.npy')
radio = pd.read_csv(FEATURES / '05_radiomics_selected.csv')

rfeat = [c for c in radio.columns if c not in META_COLS]
ri = radio.set_index('stem')

# Rows of the .npy files are 1:1 with oof_labels.csv (see 03c_oof_features.py),
# so the same boolean mask subsets all three.
keep = lbl['stem'].isin(ri.index).to_numpy()
lbl = lbl[keep].reset_index(drop=True)
cnn_pre, cnn_ft = cnn_pre[keep], cnn_ft[keep]
radio_a = ri.loc[lbl['stem'], rfeat].to_numpy(dtype=np.float64)

cls = lbl['class_name'].to_numpy()
fold = lbl['fold'].to_numpy()
FOLDS = sorted(np.unique(fold).tolist())
N, D = cnn_ft.shape

print(f'Samples (OOF)     : {N}')
print(f'CNN dimension     : {D}')
print(f'Radiomic features : {len(rfeat)}')
print(f'Classes           : {dict(zip(*np.unique(cls, return_counts=True)))}')
print(f'Folds             : {[(k, int((fold == k).sum())) for k in FOLDS]}')
print(f'Permutations      : {args.n_perm}')


# %% [cell 4] Rank / adjust / normalise helpers ------------------------------
def prepare(X: np.ndarray, sub_cls: np.ndarray, adjust: str) -> np.ndarray:
    """Column-rank X, optionally remove the per-class mean, then z-score.

    Correlating two matrices prepared this way gives, for adjust='none', the
    Spearman correlation; for adjust='class', the Spearman correlation
    partialled on the diagnosis indicator (i.e. "diagnosis-adjusted").

    Done ONCE per fold. rank(P x) == P rank(x) for a row permutation P, and
    column means/SDs are unchanged by any row permutation, so a permuted
    statistic reuses this matrix directly -- which is what makes N_PERM = 1000
    cheap enough to run on CPU.
    """
    R = rankdata(X, axis=0).astype(np.float64)
    if adjust == 'class':
        for c in np.unique(sub_cls):             # class-mean-centre the ranks
            m = sub_cls == c
            R[m] -= R[m].mean(axis=0, keepdims=True)
    R -= R.mean(axis=0, keepdims=True)
    R /= R.std(axis=0) + 1e-12
    return R


def stats_from(Rc: np.ndarray, Rr: np.ndarray) -> dict:
    """Per-CNN-dimension max |correlation| against any radiomic descriptor."""
    per_dim_max = np.abs((Rc.T @ Rr) / Rc.shape[0]).max(axis=1)
    return {
        'median_max_r':  float(np.median(per_dim_max)),
        'max_max_r':     float(per_dim_max.max()),
        'frac_above_05': float((per_dim_max > 0.5).mean()),
        'frac_above_03': float((per_dim_max > 0.3).mean()),
    }


def fold_average(per_fold: list) -> tuple:
    """(mean, sd) across folds for every statistic -- the paper's reporting unit."""
    return ({k: float(np.mean([d[k] for d in per_fold])) for k in STATS},
            {k: float(np.std([d[k] for d in per_fold])) for k in STATS})


# %% [cell 5] Conditions -----------------------------------------------------
# (id, adjust, permutation blocking, what rejecting the null would mean)
CONDITIONS = [
    ('A_fold_null', 'none', 'fold',
     "alignment exceeds chance (12b's question; does NOT address the confound)"),
    ('B_within_class_null', 'none', 'fold_class',
     'alignment exceeds what the diagnosis labels alone can produce'),
    ('C_diagnosis_adjusted', 'class', 'fold_class',
     'residual alignment survives after removing the diagnosis component'),
]
CNNS = [('Pretrained', cnn_pre), ('Fine-tuned', cnn_ft)]

records, perfold_records, null_dists = [], [], {}

for cond_id, adjust, blocking, meaning in CONDITIONS:
    print(f'\n=== {cond_id}  (adjust={adjust}, permute within {blocking}) ===')
    print(f'    rejecting H0 means: {meaning}')

    # Per fold: rank/adjust/normalise once, and precompute the index blocks
    # the permutation is allowed to shuffle within.
    prepped, blocks = {}, {}
    for k in FOLDS:
        idx = np.flatnonzero(fold == k)
        sub_cls = cls[idx]
        prepped[k] = {'radio': prepare(radio_a[idx], sub_cls, adjust)}
        for cnn_name, cnn_mat in CNNS:
            prepped[k][cnn_name] = prepare(cnn_mat[idx], sub_cls, adjust)
        blocks[k] = ([np.arange(len(idx))] if blocking == 'fold'
                     else [np.flatnonzero(sub_cls == c) for c in np.unique(sub_cls)])

    for cnn_name, _ in CNNS:
        obs_per_fold = [stats_from(prepped[k][cnn_name], prepped[k]['radio'])
                        for k in FOLDS]
        obs_mean, obs_sd = fold_average(obs_per_fold)
        for k, d in zip(FOLDS, obs_per_fold):
            perfold_records.append({'condition': cond_id, 'cnn': cnn_name,
                                    'fold': k, 'n': int((fold == k).sum()), **d})
        print(f'  --- {cnn_name} ---')
        print(f'      observed (mean+/-sd over {len(FOLDS)} folds): '
              f'median |r| = {obs_mean["median_max_r"]:.4f}+/-{obs_sd["median_max_r"]:.4f}   '
              f'rho_0.5 = {obs_mean["frac_above_05"] * 100:.2f}+/-'
              f'{obs_sd["frac_above_05"] * 100:.2f}%')

        # Null over the FOLD-AVERAGED statistic: one permutation draw shuffles
        # inside every fold, then the five fold results are averaged, so the
        # p-value applies to the same quantity the paper reports.
        null = {k: np.empty(args.n_perm) for k in STATS}
        for p in range(args.n_perm):
            per_fold = []
            for k in FOLDS:
                Rr = prepped[k]['radio']
                perm = np.empty(Rr.shape[0], dtype=np.int64)
                for b in blocks[k]:
                    perm[b] = rng.permutation(b)
                per_fold.append(stats_from(prepped[k][cnn_name], Rr[perm]))
            m, _ = fold_average(per_fold)
            for s in STATS:
                null[s][p] = m[s]
            if (p + 1) % 200 == 0:
                print(f'      permutation {p + 1}/{args.n_perm}', flush=True)
        null_dists[(cond_id, cnn_name)] = null

        for s in STATS:
            obs = obs_mean[s]
            nm, ns = float(null[s].mean()), float(null[s].std())
            p_val = (int((null[s] >= obs).sum()) + 1) / (args.n_perm + 1)
            records.append({
                'condition': cond_id, 'adjust': adjust, 'blocking': blocking,
                'cnn': cnn_name, 'statistic': s,
                'observed': round(obs, 4), 'observed_sd_folds': round(obs_sd[s], 4),
                'null_mean': round(nm, 4), 'null_std': round(ns, 4),
                # For B/C this is the part of the alignment the labels cannot
                # account for -- the effect size that matters, not the p-value.
                'excess_over_null': round(obs - nm, 4),
                'z_score': round((obs - nm) / (ns + 1e-12), 3),
                'p_value': round(p_val, 5),
                'n_perm': args.n_perm, 'n_samples': N, 'n_folds': len(FOLDS),
            })
            sig = ('***' if p_val < 0.001 else '**' if p_val < 0.01
                   else '*' if p_val < 0.05 else 'n.s.')
            print(f'      {s:<15} obs={obs:.4f}  null={nm:.4f}+/-{ns:.4f}  '
                  f'excess={obs - nm:+.4f}  z={(obs - nm) / (ns + 1e-12):+.2f}  '
                  f'p={p_val:.5f}  {sig}')

df = pd.DataFrame(records)
df.to_csv(RESULTS / '12c_within_class_permutation.csv', index=False)
pd.DataFrame(perfold_records).to_csv(
    RESULTS / '12c_within_class_permutation_perfold.csv', index=False)
print(f'\nSaved -> {RESULTS / "12c_within_class_permutation.csv"}')
print(f'Saved -> {RESULTS / "12c_within_class_permutation_perfold.csv"}')


# %% [cell 6] Digest ---------------------------------------------------------
def pick(cond, cnn, stat):
    return df[(df.condition == cond) & (df.cnn == cnn)
              & (df.statistic == stat)].iloc[0]


lines = [
    'Class-conditional permutation test for CNN <-> radiomic alignment',
    '=' * 78, '',
    f'Samples (out-of-fold) : {N}   ({len(FOLDS)} folds, per-fold then averaged)',
    f'CNN dimension         : {D}',
    f'Radiomic descriptors  : {len(rfeat)}  ({", ".join(rfeat)})',
    f'Permutations          : {args.n_perm}   (p resolution {1 / (args.n_perm + 1):.5f})',
    f'Seed                  : {args.seed}', '',
    'Protocol: every statistic is computed inside a held-out fold and averaged',
    'across the five folds (paper Sec. 2.4); permutations are drawn inside a',
    'fold, so the p-value applies to the fold-averaged number.', '',
    'Conditions',
    '-' * 78,
]
for cond_id, adjust, blocking, meaning in CONDITIONS:
    lines.append(f'  {cond_id:<22} adjust={adjust:<5} permute-within={blocking:<11} '
                 f'-> {meaning}')
lines += ['', 'Significance: *** p<0.001   ** p<0.01   * p<0.05', '', '-' * 108]

for _, r in df.iterrows():
    sig = ('***' if r['p_value'] < 0.001 else '**' if r['p_value'] < 0.01
           else '*' if r['p_value'] < 0.05 else 'n.s.')
    lines.append(
        f'{r["condition"]:<22} {r["cnn"]:<11} {r["statistic"]:<15} '
        f'obs={r["observed"]:.4f}+/-{r["observed_sd_folds"]:.4f}  '
        f'null={r["null_mean"]:.4f}+/-{r["null_std"]:.4f}  '
        f'excess={r["excess_over_null"]:+.4f}  z={r["z_score"]:+7.2f}  '
        f'p={r["p_value"]:.5f}  {sig}')

a = pick('A_fold_null', 'Fine-tuned', 'frac_above_05')
b = pick('B_within_class_null', 'Fine-tuned', 'frac_above_05')
c = pick('C_diagnosis_adjusted', 'Fine-tuned', 'frac_above_05')
lines += [
    '', '=' * 78,
    'HEADLINE (fine-tuned CNN, rho_0.5 = fraction of dims with max |r| > 0.5)',
    '=' * 78,
    f'  A  fold null          observed {a["observed"] * 100:6.2f}%   '
    f'null {a["null_mean"] * 100:6.2f}%   p={a["p_value"]:.5f}',
    f'  B  within-class null  observed {b["observed"] * 100:6.2f}%   '
    f'null {b["null_mean"] * 100:6.2f}%   p={b["p_value"]:.5f}',
    f'  C  diagnosis-adjust.  observed {c["observed"] * 100:6.2f}%   '
    f'null {c["null_mean"] * 100:6.2f}%   p={c["p_value"]:.5f}', '',
    f'  Diagnosis component: rho_0.5 falls {a["observed"] * 100:.2f}% -> '
    f'{c["observed"] * 100:.2f}% once diagnosis is partialled out '
    f'({(1 - c["observed"] / max(a["observed"], 1e-12)) * 100:.1f}% of the raw '
    f'alignment was the class signal).',
    f'  Label-manufactured floor: under B the labels alone produce '
    f'{b["null_mean"] * 100:.2f}%; the observed value exceeds it by '
    f'{b["excess_over_null"] * 100:+.2f} pp.', '',
    '  Reading condition C:',
    '    p < 0.05 AND a non-trivial excess over the null',
    '        -> alignment survives the label confound; the journal paper can',
    '           claim the CNN encodes radiomic structure beyond the label.',
    '    p >= 0.05, or significant but with a negligible excess',
    '        -> the apparent semantic alignment is label-driven. Still',
    '           publishable, but as a methodological warning about',
    '           representation-alignment studies, not as a positive claim.',
    '',
    '  Note: judge C by excess_over_null, not by p alone. With 2,048 dimensions',
    '  a tiny, clinically meaningless excess can still be highly significant.',
]

txt_path = RESULTS / '12c_within_class_permutation.txt'
txt_path.write_text('\n'.join(lines), encoding='utf-8')
print(f'Saved -> {txt_path}')


# %% [cell 7] Sanity check against the published Table 2 ---------------------
print('\n=== Sanity check: condition A vs the paper (Table 2, "Overall (19)") ===')
ok, warned = True, False
for (cnn_name, stat), (ref, critical) in PAPER_REF.items():
    got = pick('A_fold_null', cnn_name, stat)['observed']
    close = abs(got - ref) <= max(0.01, 0.05 * ref)   # 1 pp or 5 % tolerance
    verdict = 'PASS' if close else ('FAIL' if critical else 'WARN')
    ok &= close or not critical
    warned |= not close and not critical
    print(f'  {cnn_name:<11} {stat:<15} script={got:.4f}  paper={ref:.4f}  '
          f'{verdict}{"" if critical else "  (non-critical)"}')
print('  => ' + ('PASS: condition A reproduces the published headline numbers, '
                 'so the permutation results are trustworthy.'
                 if ok else
                 'FAIL: condition A does not reproduce Table 2. Something '
                 'upstream changed (features, radiomic selection, or fold '
                 'assignment). DO NOT use the permutation numbers until this '
                 'is resolved.'))
if warned:
    print('     (a non-critical cell disagrees with Table 2 -- see PAPER_REF '
          'in cell 2 for what is known about it)')
print()
print('\n'.join(lines[-22:]))


# %% [cell 8] Null-distribution figures --------------------------------------
def make_figure(stat: str, pretty: str, fname: str):
    fig, axes = plt.subplots(2, len(CONDITIONS), figsize=(5 * len(CONDITIONS), 7))
    for i, (cnn_name, _) in enumerate(CNNS):
        for j, (cond_id, _, _, _) in enumerate(CONDITIONS):
            ax = axes[i, j]
            null = null_dists[(cond_id, cnn_name)][stat]
            obs = pick(cond_id, cnn_name, stat)['observed']
            ax.hist(null, bins=30, color='#9e9e9e', edgecolor='black',
                    linewidth=0.4, label='null')
            ax.axvline(obs, color='#c0392b', linewidth=2.2,
                       label=f'observed = {obs:.4f}')
            ax.set_title(f'{cnn_name} | {cond_id}', fontsize=10)
            ax.set_xlabel(pretty)
            ax.set_ylabel('count' if j == 0 else '')
            ax.legend(fontsize=8, frameon=False)
            ax.grid(alpha=0.3)
    fig.suptitle(f'Null distributions of {pretty} '
                 f'(fold-averaged; N_perm={args.n_perm}, n={N})',
                 fontsize=12, weight='bold')
    fig.tight_layout()
    fig.savefig(RESULTS / fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved -> {RESULTS / fname}')


make_figure('frac_above_05', r'$\rho_{0.5}$ (fraction of dims with max $|r|>0.5$)',
            '12c_within_class_permutation_frac05.png')
make_figure('median_max_r', r'median per-dim max $|r|$',
            '12c_within_class_permutation_median.png')

print('\n=== Done ===')
print('Next: re-run after fold-internal radiomic feature selection before the '
      'numbers go into the paper (see the caveat in the docstring).')
