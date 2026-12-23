"""
10_bootstrap_ci.py
==================
Compute 95% bootstrap confidence intervals for all core metrics reported
in §3 of the report. Every "point estimate" in the paper (test accuracy,
ARI, max |r|, Grad-CAM IoU, etc.) is upgraded to "point + [CI_lo, CI_hi]"
so reviewers can assess statistical robustness.

Method
------
For each metric:
  1. Resample the underlying samples *with replacement* N_BOOT times.
  2. Recompute the metric on each resample.
  3. Report the 2.5th / 50th / 97.5th percentile of the bootstrap distribution
     as the 95% CI.

For clustering metrics, K-means is re-fit on each bootstrap sample (with
n_init=5 + random_state=42 to keep results deterministic per resample).
For correlation metrics, the full Spearman matrix is recomputed.

Inputs:
  out(3,'cnn_pretrained.npy','features')
  out(3,'cnn_finetuned.npy','features')
  out(5,'radiomics_selected.csv','features')
  out(3,'labels.csv','features')
  out(9,'gradcam_metrics.csv','results')         (from 09_gradcam_analysis)

Outputs:
  out(10,'bootstrap_ci_summary.csv','results')   (one row per metric)
  out(10,'bootstrap_ci_summary.txt','results')   (human-readable report)
"""

# %% [cell 1] Imports --------------------------------------------------------
from pipeline_config import *
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from scipy.stats import rankdata

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score,
    precision_recall_fscore_support, accuracy_score,
)


# %% [cell 2] Paths and constants -------------------------------------------
CLASS_NAMES = ['glioma', 'meningioma', 'pituitary']

# Bootstrap iteration counts. Heavier metrics use fewer iterations to stay
# under ~30 min total runtime; classification / Grad-CAM / correlation are
# cheap so they get the full 1000.
N_BOOT_CLASSIFICATION = 1000
N_BOOT_CLUSTERING     = 300   # K-means is the slow one (~0.2s each x 3 sets)
N_BOOT_CORRELATION    = 500   # Spearman matrix is moderately fast
N_BOOT_GRADCAM        = 1000  # just resampling per-sample numbers

SEED = 42
rng  = np.random.default_rng(SEED)

print(f'N_BOOT  (classification): {N_BOOT_CLASSIFICATION}')
print(f'N_BOOT  (clustering)    : {N_BOOT_CLUSTERING}')
print(f'N_BOOT  (correlation)   : {N_BOOT_CORRELATION}')
print(f'N_BOOT  (gradcam)       : {N_BOOT_GRADCAM}')


# %% [cell 3] Bootstrap helper ---------------------------------------------
def bootstrap_ci(values: np.ndarray, ci: float = 0.95) -> tuple:
    """Given the bootstrap distribution of a metric, return
    (median, ci_lo, ci_hi) at the requested confidence level."""
    alpha = (1 - ci) / 2
    lo = float(np.percentile(values, 100 * alpha))
    md = float(np.median(values))
    hi = float(np.percentile(values, 100 * (1 - alpha)))
    return md, lo, hi


# Container for all results (we'll flatten to one CSV at the end)
all_results = []


def record(metric: str, point: float, ci_lo: float, ci_hi: float,
           sample_size: int, n_boot: int):
    """Append a record to the global results list, also print it nicely."""
    all_results.append({
        'metric': metric,
        'point':  round(point, 4),
        'ci_lo':  round(ci_lo, 4),
        'ci_hi':  round(ci_hi, 4),
        'sample_size': sample_size,
        'n_boot':      n_boot,
    })
    print(f'  {metric:<45} {point:.4f}  [{ci_lo:.4f}, {ci_hi:.4f}]')


# %% [cell 4] Classification metrics (n = 308 test samples) -----------------
print('\n=== (1) Classification metrics ===')

# Load predictions from gradcam_metrics.csv (already has y_true + y_pred)
gc = pd.read_csv(out(9, 'gradcam_metrics.csv', 'results'))
y_true = gc['class_id'].to_numpy()
y_pred = gc['pred_class_id'].to_numpy()
n_test = len(y_true)
print(f'  n_test = {n_test}')

# Point estimates
acc_point = float(accuracy_score(y_true, y_pred))
prec_p, rec_p, f1_p, _ = precision_recall_fscore_support(
    y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
    y_true, y_pred, average='macro', labels=[0, 1, 2], zero_division=0)

# Bootstrap
acc_boot = np.empty(N_BOOT_CLASSIFICATION)
prec_boot = np.empty((N_BOOT_CLASSIFICATION, 3))
rec_boot  = np.empty((N_BOOT_CLASSIFICATION, 3))
f1_boot   = np.empty((N_BOOT_CLASSIFICATION, 3))
macro_f1_boot = np.empty(N_BOOT_CLASSIFICATION)

for b in tqdm(range(N_BOOT_CLASSIFICATION), desc='classification'):
    idx = rng.integers(0, n_test, size=n_test)
    yt, yp = y_true[idx], y_pred[idx]
    # accuracy uses both, F1/P/R need labels=[0,1,2] in case a class is empty
    acc_boot[b] = accuracy_score(yt, yp)
    p, r, f, _ = precision_recall_fscore_support(
        yt, yp, average=None, labels=[0, 1, 2], zero_division=0)
    prec_boot[b] = p
    rec_boot[b]  = r
    f1_boot[b]   = f
    macro_f1_boot[b] = f.mean()

md, lo, hi = bootstrap_ci(acc_boot)
record('Test accuracy', acc_point, lo, hi, n_test, N_BOOT_CLASSIFICATION)

md, lo, hi = bootstrap_ci(macro_f1_boot)
record('Macro F1', macro_f1, lo, hi, n_test, N_BOOT_CLASSIFICATION)

for i, c in enumerate(CLASS_NAMES):
    md, lo, hi = bootstrap_ci(f1_boot[:, i])
    record(f'F1 ({c})', float(f1_p[i]), lo, hi, n_test, N_BOOT_CLASSIFICATION)


# %% [cell 5] Load val + test features for downstream sections --------------
print('\n=== Loading features for clustering / correlation bootstrap ===')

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
y_cluster = analysis['class_id'].to_numpy()
N = len(analysis)
print(f'  val+test n = {N}')


# %% [cell 6] Clustering metrics --------------------------------------------
# For each feature set: standardize -> (PCA-95 for CNN) -> bootstrap KMeans.
print('\n=== (2) Clustering metrics ===')


def prepare(X: np.ndarray, do_pca: bool, pca_var: float = 0.95) -> np.ndarray:
    X_s = StandardScaler().fit_transform(X)
    if do_pca:
        X_s = PCA(n_components=pca_var, random_state=SEED).fit_transform(X_s)
    return X_s


# Prep once (we'll bootstrap the rows of the prepared matrix)
X_pre = prepare(cnn_pre_a, do_pca=True)
X_ft  = prepare(cnn_ft_a,  do_pca=True)
X_rad = prepare(radio_a,   do_pca=False)

feature_sets = [
    ('CNN_pretrained', X_pre),
    ('CNN_finetuned',  X_ft),
    ('Radiomics',      X_rad),
]


def cluster_metrics(X: np.ndarray, y: np.ndarray) -> dict:
    """Run K-means k=3 once and return all four metrics."""
    km = KMeans(n_clusters=3, n_init=5, random_state=SEED).fit(X)
    labels = km.labels_
    return {
        'silhouette': silhouette_score(X, labels),
        'ch':         calinski_harabasz_score(X, labels),
        'ari':        adjusted_rand_score(y, labels),
        'nmi':        normalized_mutual_info_score(y, labels),
    }


for name, X in feature_sets:
    print(f'\n  --- {name} ---')

    # Point estimate
    point = cluster_metrics(X, y_cluster)

    # Bootstrap
    boot = {k: np.empty(N_BOOT_CLUSTERING) for k in ('silhouette', 'ch',
                                                      'ari', 'nmi')}
    for b in tqdm(range(N_BOOT_CLUSTERING), desc=name, leave=False):
        idx = rng.integers(0, N, size=N)
        try:
            res = cluster_metrics(X[idx], y_cluster[idx])
            for k, v in res.items():
                boot[k][b] = v
        except Exception:
            for k in boot:
                boot[k][b] = np.nan

    for k in ('silhouette', 'ch', 'ari', 'nmi'):
        md, lo, hi = bootstrap_ci(boot[k][~np.isnan(boot[k])])
        record(f'{name} {k.upper() if k=="ch" else k.capitalize()}',
               float(point[k]), lo, hi, N, N_BOOT_CLUSTERING)


# %% [cell 7] Correlation metrics: median |r| + max |r| ---------------------
print('\n=== (3) Correlation metrics (CNN dims vs radiomics) ===')


def pearson_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Xz = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    Yz = (Y - Y.mean(axis=0)) / (Y.std(axis=0) + 1e-12)
    return (Xz.T @ Yz) / X.shape[0]


def spearman_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Xr = np.apply_along_axis(rankdata, 0, X)
    Yr = np.apply_along_axis(rankdata, 0, Y)
    return pearson_corr(Xr, Yr)


def corr_stats(cnn: np.ndarray, radio: np.ndarray) -> dict:
    """For each CNN dim, find max |r| with any radiomic.
    Return the median and max of those per-dim max values."""
    M = np.abs(spearman_corr(cnn, radio))         # (n_dims, n_radio)
    per_dim_max = M.max(axis=1)                    # (n_dims,)
    return {
        'median_max_abs_r': float(np.median(per_dim_max)),
        'max_max_abs_r':    float(per_dim_max.max()),
        'frac_above_05':    float((per_dim_max > 0.5).mean()),
    }


for cnn_name, cnn_mat in [('Pretrained', cnn_pre_a), ('Fine-tuned', cnn_ft_a)]:
    print(f'\n  --- {cnn_name} CNN ---')
    point = corr_stats(cnn_mat, radio_a)

    boot = {k: np.empty(N_BOOT_CORRELATION) for k in
            ('median_max_abs_r', 'max_max_abs_r', 'frac_above_05')}
    for b in tqdm(range(N_BOOT_CORRELATION), desc=cnn_name, leave=False):
        idx = rng.integers(0, N, size=N)
        res = corr_stats(cnn_mat[idx], radio_a[idx])
        for k, v in res.items():
            boot[k][b] = v

    md, lo, hi = bootstrap_ci(boot['median_max_abs_r'])
    record(f'{cnn_name} CNN  Spearman median |r|',
           point['median_max_abs_r'], lo, hi, N, N_BOOT_CORRELATION)

    md, lo, hi = bootstrap_ci(boot['max_max_abs_r'])
    record(f'{cnn_name} CNN  Spearman max |r|',
           point['max_max_abs_r'], lo, hi, N, N_BOOT_CORRELATION)

    md, lo, hi = bootstrap_ci(boot['frac_above_05'])
    record(f'{cnn_name} CNN  fraction of dims with |r| > 0.5',
           point['frac_above_05'], lo, hi, N, N_BOOT_CORRELATION)


# %% [cell 8] Grad-CAM++ metrics --------------------------------------------
print('\n=== (4) Grad-CAM++ metrics (308 test samples) ===')

# gc already loaded in cell 4; per-sample columns iou_t5, coverage_t5,
# specificity_t5, soft_iou are pre-computed by 09_gradcam_analysis.
gradcam_metrics_columns = [
    ('Grad-CAM++ IoU (thr=0.5)',    'iou_t5'),
    ('Grad-CAM++ IoU (thr=0.3)',    'iou_t3'),
    ('Grad-CAM++ Soft IoU',         'soft_iou'),
    ('Grad-CAM++ Coverage (thr=0.5)', 'coverage_t5'),
    ('Grad-CAM++ Coverage (thr=0.3)', 'coverage_t3'),
    ('Grad-CAM++ Specificity (thr=0.5)', 'specificity_t5'),
]

for metric_name, col in gradcam_metrics_columns:
    if col not in gc.columns:
        print(f'  [skip] {col} not in gradcam_metrics.csv')
        continue
    vals = gc[col].to_numpy()
    point = float(vals.mean())

    boot = np.empty(N_BOOT_GRADCAM)
    for b in range(N_BOOT_GRADCAM):
        idx = rng.integers(0, n_test, size=n_test)
        boot[b] = vals[idx].mean()

    md, lo, hi = bootstrap_ci(boot)
    record(metric_name, point, lo, hi, n_test, N_BOOT_GRADCAM)


# %% [cell 9] Save outputs --------------------------------------------------
print('\n=== Saving outputs ===')
df_out = pd.DataFrame(all_results)
csv_path = out(10, 'bootstrap_ci_summary.csv', 'results')
df_out.to_csv(csv_path, index=False)
print(f'  CSV  -> {csv_path}')

# Human-readable text report
txt_path = out(10, 'bootstrap_ci_summary.txt', 'results')
with open(txt_path, 'w', encoding='utf-8') as f:
    f.write('Bootstrap 95% confidence intervals\n')
    f.write('=' * 72 + '\n\n')
    f.write(f'{"Metric":<45}{"Point":>10}{"  [CI_lo,   CI_hi]":>22}\n')
    f.write('-' * 77 + '\n')
    for _, row in df_out.iterrows():
        f.write(f'{row["metric"]:<45}{row["point"]:>10.4f}'
                f'  [{row["ci_lo"]:.4f}, {row["ci_hi"]:.4f}]\n')

print(f'  TXT  -> {txt_path}')


# %% [cell 10] Ready-to-paste report snippets ------------------------------
print('\n=== Ready-to-paste snippets for the report ===\n')

# Helper to format a single CI line
def fmt(metric_name: str) -> str:
    row = df_out[df_out['metric'] == metric_name]
    if len(row) == 0:
        return f'[{metric_name} not found]'
    r = row.iloc[0]
    return f'{r["point"]:.3f} [95% CI: {r["ci_lo"]:.3f}, {r["ci_hi"]:.3f}]'


print('For §3.2 (table 4 caption / paragraph):')
print(f'  Test accuracy: {fmt("Test accuracy")}')
print(f'  Macro F1:      {fmt("Macro F1")}')
for c in CLASS_NAMES:
    print(f'  F1 ({c}): {fmt(f"F1 ({c})")}')

print('\nFor §3.4 (table 6):')
for fs in ['CNN_pretrained', 'CNN_finetuned', 'Radiomics']:
    print(f'  {fs}:')
    for m in ['Silhouette', 'CH', 'Ari', 'Nmi']:
        print(f'    {m:<12} {fmt(f"{fs} {m}")}')

print('\nFor §3.6 (table 7):')
for ct in ['Pretrained', 'Fine-tuned']:
    print(f'  {ct} CNN:')
    for m in ['Spearman median |r|', 'Spearman max |r|',
              'fraction of dims with |r| > 0.5']:
        print(f'    {m:<35} {fmt(f"{ct} CNN  {m}")}')

print('\nFor §3.7 (table 8):')
for m in ['Grad-CAM++ IoU (thr=0.5)', 'Grad-CAM++ IoU (thr=0.3)',
          'Grad-CAM++ Soft IoU',
          'Grad-CAM++ Coverage (thr=0.5)', 'Grad-CAM++ Coverage (thr=0.3)',
          'Grad-CAM++ Specificity (thr=0.5)']:
    print(f'  {m:<35} {fmt(m)}')

print('\nDone. Total metrics with CI:', len(df_out))
