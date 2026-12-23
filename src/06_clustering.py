"""
06_clustering.py
================
Clustering analysis to quantify the separability of three feature sets:
  - CNN pretrained   (ImageNet ResNet50, GAP 2048-d, no task training)
  - CNN finetuned    (after the 3-class training in step 02)
  - Radiomics        (23 selected handcrafted features from step 05)

For each feature set, run K-means and GMM with k=3 clusters and compute:
  Internal (cluster compactness, NO true labels needed):
    - Silhouette Coefficient   [-1, 1]   higher better
    - Calinski-Harabasz Index  [0, inf]  higher better
  External (agreement with true labels):
    - Adjusted Rand Index (ARI)  [-1, 1]   higher better, 0 = random
    - Normalized Mutual Info (NMI) [0, 1]   higher better

To avoid the fine-tuned CNN's "memorization bias" on the training set, only
val + test samples are used for the analysis (paper-style hold-out).

CNN features are first PCA-reduced to 95% variance (proposal: 困難 1) so the
2048-dim space does not dominate clustering by curse of dimensionality.

Inputs:
  out(3,'cnn_pretrained.npy','features')
  out(3,'cnn_finetuned.npy','features')
  out(5,'radiomics_selected.csv','features')
  out(3,'labels.csv','features')

Outputs:
  out(6,'clustering_metrics.csv','results')
  out(6,'clustering_metrics.png','results')
"""

# %% [cell 1] Imports --------------------------------------------------------
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score,
)


# %% [cell 2] Paths and constants -------------------------------------------
from pipeline_config import *

SEED       = 42
N_CLUSTERS = 3
PCA_VAR    = 0.95          # keep enough components for 95% variance

print(f'FEATURES: {FEATURES}')
print(f'RESULTS:  {RESULTS}')


# %% [cell 3] Load all feature sets + align by stem -------------------------
labels_df = pd.read_csv(out(3, 'labels.csv', 'features'))
cnn_pre   = np.load(out(3, 'cnn_pretrained.npy', 'features'))
cnn_ft    = np.load(out(3, 'cnn_finetuned.npy', 'features'))
radio_df  = pd.read_csv(out(5, 'radiomics_selected.csv', 'features'))

print(f'labels:     {labels_df.shape}')
print(f'cnn_pre:    {cnn_pre.shape}')
print(f'cnn_ft:     {cnn_ft.shape}')
print(f'radiomics:  {radio_df.shape}')

assert len(labels_df) == cnn_pre.shape[0] == cnn_ft.shape[0]


# %% [cell 4] Merge and filter to val + test --------------------------------
# Merge labels (with row_idx pointing into CNN arrays) with radiomics by stem.
# inner join keeps only samples that have ALL three feature sets.
radio_features = [c for c in radio_df.columns
                  if c not in ('stem', 'class_id', 'class_name', 'split')]
merged = labels_df.merge(radio_df[['stem'] + radio_features],
                         on='stem', how='inner')
print(f'After inner merge: {len(merged)} samples have all three feature sets')

# Filter: val + test only (avoid fine-tuned CNN's train-set memorization)
analysis = merged[merged['split'].isin(('valid', 'test'))].reset_index(drop=True)
print(f'\nAnalysis (val + test): {len(analysis)} samples')
print(analysis['class_name'].value_counts())

cnn_pre_a = cnn_pre[analysis['row_idx'].to_numpy()]
cnn_ft_a  = cnn_ft [analysis['row_idx'].to_numpy()]
radio_a   = analysis[radio_features].to_numpy()
y_true    = analysis['class_id'].to_numpy()

print(f'\nShapes  -- cnn_pre {cnn_pre_a.shape}, cnn_ft {cnn_ft_a.shape}, '
      f'radio {radio_a.shape}, y {y_true.shape}')


# %% [cell 5] Helper: standardise + (optional) PCA --------------------------
def prepare(X: np.ndarray, do_pca: bool = False) -> tuple[np.ndarray, int]:
    """StandardScaler then optional PCA to 95% variance.
    Returns (X_prepared, n_dim_after)."""
    X_s = StandardScaler().fit_transform(X)
    if not do_pca:
        return X_s, X_s.shape[1]
    pca = PCA(n_components=PCA_VAR, random_state=SEED)
    X_p = pca.fit_transform(X_s)
    return X_p, X_p.shape[1]


def cluster_and_score(X, y_true, name, k=N_CLUSTERS):
    """Run K-means and GMM, return one row of metrics."""
    row = {'feature_set': name, 'n_features': X.shape[1], 'n_samples': X.shape[0]}

    km        = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(X)
    km_labels = km.labels_
    row['kmeans_silhouette'] = silhouette_score(X, km_labels)
    row['kmeans_ch']         = calinski_harabasz_score(X, km_labels)
    row['kmeans_ari']        = adjusted_rand_score(y_true, km_labels)
    row['kmeans_nmi']        = normalized_mutual_info_score(y_true, km_labels)

    gmm        = GaussianMixture(n_components=k, random_state=SEED,
                                 n_init=3, covariance_type='full',
                                 reg_covar=1e-3).fit(X)   # regularize: avoid singular cov
    gmm_labels = gmm.predict(X)
    row['gmm_silhouette'] = silhouette_score(X, gmm_labels)
    row['gmm_ch']         = calinski_harabasz_score(X, gmm_labels)
    row['gmm_ari']        = adjusted_rand_score(y_true, gmm_labels)
    row['gmm_nmi']        = normalized_mutual_info_score(y_true, gmm_labels)

    return row


# %% [cell 6] Run all three feature sets ------------------------------------
results = []

print('=== CNN pretrained (PCA -> 95% variance) ===')
X_pre, dim_pre = prepare(cnn_pre_a, do_pca=True)
print(f'PCA reduced {cnn_pre_a.shape[1]} -> {dim_pre} components')
results.append(cluster_and_score(X_pre, y_true, 'CNN_pretrained'))

print('\n=== CNN fine-tuned (PCA -> 95% variance) ===')
X_ft, dim_ft = prepare(cnn_ft_a, do_pca=True)
print(f'PCA reduced {cnn_ft_a.shape[1]} -> {dim_ft} components')
results.append(cluster_and_score(X_ft, y_true, 'CNN_finetuned'))

print('\n=== Radiomics (23 features, no PCA) ===')
X_rad, dim_rad = prepare(radio_a, do_pca=False)
print(f'Standardised {radio_a.shape[1]} features (no PCA needed)')
results.append(cluster_and_score(X_rad, y_true, 'Radiomics'))


# %% [cell 7] Save and display results table --------------------------------
results_df = pd.DataFrame(results)
out_csv = out(6, 'clustering_metrics.csv', 'results')
results_df.to_csv(out_csv, index=False)
print(f'Saved -> {out_csv}')

# Pretty-print the results table (transposed for readability)
print('\n=== Clustering results ===')
display_df = results_df.set_index('feature_set').T
print(display_df.round(4))


# %% [cell 8] Bar-chart visualisation ---------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

metrics_to_plot = ['silhouette', 'ch', 'ari', 'nmi']
metric_titles = {
    'silhouette': 'Silhouette Coefficient  (higher = tighter clusters)',
    'ch':         'Calinski-Harabasz Index (higher = better separation)',
    'ari':        'Adjusted Rand Index     (higher = matches true labels)',
    'nmi':        'Normalized Mutual Info  (higher = matches true labels)',
}

x = np.arange(len(results_df))
width = 0.35
for ax, metric in zip(axes.flat, metrics_to_plot):
    km_vals  = results_df[f'kmeans_{metric}'].to_numpy()
    gmm_vals = results_df[f'gmm_{metric}'].to_numpy()
    ax.bar(x - width/2, km_vals,  width, label='K-means', color='#4a90d9')
    ax.bar(x + width/2, gmm_vals, width, label='GMM',     color='#e07b39')
    for i, (v1, v2) in enumerate(zip(km_vals, gmm_vals)):
        ax.text(i - width/2, v1, f'{v1:.3f}', ha='center', va='bottom', fontsize=8)
        ax.text(i + width/2, v2, f'{v2:.3f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(results_df['feature_set'], rotation=10)
    ax.set_title(metric_titles[metric])
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
out_png = out(6, 'clustering_metrics.png', 'results')
plt.savefig(out_png, dpi=120, bbox_inches='tight')
plt.show()
print(f'Figure saved -> {out_png}')
