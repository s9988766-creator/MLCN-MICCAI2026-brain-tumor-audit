"""
07_dim_reduction_viz.py
========================
Project each feature set down to 2D for visual inspection. Three methods
side-by-side answer different questions:

  PCA      Linear, fast. Shows the broadest axes of variance.
  t-SNE    Nonlinear, preserves local neighborhoods. Best for "are points
           of the same class near each other?".
  UMAP     Nonlinear, preserves both local and some global structure.
           Usually clearer / faster than t-SNE.

Layout: 3 feature sets (rows) x 3 methods (columns) = 9 scatter plots,
colored by true class label. The hope is that fine-tuned CNN forms three
clean clusters, while pretrained CNN does not.

Inputs:
  out(3,'cnn_pretrained.npy','features')
  out(3,'cnn_finetuned.npy','features')
  out(5,'radiomics_selected.csv','features')
  out(3,'labels.csv','features')

Outputs:
  out(7,'dim_reduction_scatter.png','results')
  out(7,'dim_reduction_2d.npz','results')   (the 2D coords, in case you want
                                             to re-plot or annotate later)
"""

# %% [cell 0] Install UMAP (not in stock Colab) -----------------------------
# umap-learn is pre-installed in the venv; on Colab run: !pip install -q umap-learn


# %% [cell 1] Imports --------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap


# %% [cell 2] Paths and constants -------------------------------------------
from pipeline_config import *

SEED        = 42
CLASS_NAMES = ['glioma', 'meningioma', 'pituitary']
CLASS_COLORS = {'glioma': '#d62728', 'meningioma': '#1f77b4', 'pituitary': '#2ca02c'}

# Pre-PCA to this many dims before running t-SNE/UMAP. Standard sklearn
# recommendation -- speeds up nonlinear methods and dampens noise.
PCA_PREP_DIM = 50


# %% [cell 3] Load all feature sets + align (same logic as step 06) ---------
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
y_true    = analysis['class_id'].to_numpy()
class_str = analysis['class_name'].to_numpy()

print(f'Analysis samples: {len(y_true)}')
print(f'  cnn_pre:  {cnn_pre_a.shape}')
print(f'  cnn_ft:   {cnn_ft_a.shape}')
print(f'  radio:    {radio_a.shape}')


# %% [cell 4] Dim-reduction helper ------------------------------------------
def reduce_to_2d(X: np.ndarray, method: str, do_pca_prep: bool) -> np.ndarray:
    """Standardize, optionally PCA-prep, then reduce to 2D with `method`."""
    X_s = StandardScaler().fit_transform(X)

    # PCA preprocessing for high-dim features. Speeds up t-SNE/UMAP and
    # filters out noise dimensions.
    if do_pca_prep and X_s.shape[1] > PCA_PREP_DIM:
        X_s = PCA(n_components=PCA_PREP_DIM, random_state=SEED).fit_transform(X_s)

    if method == 'PCA':
        return PCA(n_components=2, random_state=SEED).fit_transform(X_s)
    if method == 't-SNE':
        return TSNE(n_components=2, random_state=SEED,
                    perplexity=30, init='pca',
                    learning_rate='auto').fit_transform(X_s)
    if method == 'UMAP':
        return umap.UMAP(n_components=2, random_state=SEED,
                         n_neighbors=15, min_dist=0.1).fit_transform(X_s)
    raise ValueError(f'unknown method: {method}')


# %% [cell 5] Run all 9 projections (3 feature sets x 3 methods) ------------
feature_sets = [
    ('CNN_pretrained', cnn_pre_a, True),   # do PCA prep (high-dim)
    ('CNN_finetuned',  cnn_ft_a,  True),   # do PCA prep (high-dim)
    ('Radiomics',      radio_a,   False),  # only 23 features, skip PCA prep
]
methods = ['PCA', 't-SNE', 'UMAP']

projections = {}     # {(feat_name, method): np.ndarray (N, 2)}
for name, X, do_pca_prep in feature_sets:
    for method in methods:
        print(f'  reducing {name:16s} via {method:6s} ... ', end='', flush=True)
        Z = reduce_to_2d(X, method, do_pca_prep)
        projections[(name, method)] = Z
        print(f'done, shape {Z.shape}')


# %% [cell 6] Plot 3x3 grid of scatters -------------------------------------
fig, axes = plt.subplots(len(feature_sets), len(methods),
                         figsize=(13, 12))

for i, (name, X, _) in enumerate(feature_sets):
    for j, method in enumerate(methods):
        ax = axes[i, j]
        Z = projections[(name, method)]
        for cls in CLASS_NAMES:
            mask = class_str == cls
            ax.scatter(Z[mask, 0], Z[mask, 1],
                       c=CLASS_COLORS[cls], s=8, alpha=0.55,
                       label=cls, edgecolors='none')
        ax.set_title(f'{name}  /  {method}', fontsize=10)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        if i == 0 and j == 0:
            ax.legend(fontsize=8, markerscale=2, loc='best')

plt.tight_layout()
fig_path = out(7, 'dim_reduction_scatter.png', 'results')
plt.savefig(fig_path, dpi=130, bbox_inches='tight')
plt.show()
print(f'\nFigure saved -> {fig_path}')


# %% [cell 7] Save 2D coords for later re-plotting --------------------------
save_dict = {
    f'{name}__{method}': projections[(name, method)]
    for (name, method) in projections
}
save_dict['y_true']    = y_true
save_dict['class_str'] = class_str.astype(object)
np.savez(out(7, 'dim_reduction_2d.npz', 'results'), **save_dict)
print(f'Saved 2D coordinates -> {out(7, "dim_reduction_2d.npz", "results")}')
print(f'Keys: {list(save_dict.keys())[:6]} ... ({len(save_dict)} total)')
