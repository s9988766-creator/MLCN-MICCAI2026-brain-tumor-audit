# -*- coding: utf-8 -*-
"""
oof_analysis.py — OUT-OF-FOLD interpretability (5-fold-consistent), saved SEPARATELY
====================================================================================
Extracts OOF CNN features (each sample via the fold model that did NOT train on it)
and re-runs clustering + CNN<->radiomics correlation on ALL samples. Writes ONLY
`oof_`-prefixed files; does NOT touch the existing 03/06/08 outputs.

Outputs:
  features/oof_cnn_pretrained.npy , features/oof_cnn_finetuned.npy
  features/oof_labels.csv
  results/oof_clustering_metrics.csv
  results/oof_correlation_summary.csv
"""
from pipeline_config import *
import numpy as np
import pandas as pd
import h5py
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             adjusted_rand_score, normalized_mutual_info_score)
from scipy.stats import rankdata

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG, BATCH, SEED = 224, 64, 42
# CVIND is resolved by pipeline_config (repo data/cvind.mat, or $MLCN_CVIND).

# ---- folds + samples ------------------------------------------------------
with h5py.File(ensure_cvind(), 'r') as f:
    fv = np.array(f[[k for k in f.keys() if not k.startswith('#')][0]]).ravel().astype(int)
fold_of = {i + 1: int(fv[i]) for i in range(len(fv))}
df = pd.read_csv(SPLIT_PATIENT)
df['crop_path'] = df.apply(
    lambda r: str(PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png"), axis=1)
df = df[df['crop_path'].apply(lambda p: Path(p).exists())].reset_index(drop=True)
df['fold'] = df['prefix'].astype(int).map(fold_of)
df = df.dropna(subset=['fold']).reset_index(drop=True); df['fold'] = df['fold'].astype(int)
N = len(df); print(f'N = {N}')

TF = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
class DS(Dataset):
    def __init__(s, d): s.d = d.reset_index(drop=True)
    def __len__(s): return len(s.d)
    def __getitem__(s, i): return TF(Image.open(s.d.iloc[i]['crop_path']).convert('RGB')), 0

@torch.no_grad()
def extract(model, d):
    model.eval(); out_ = []
    for x, _ in DataLoader(DS(d), BATCH, shuffle=False, num_workers=0, pin_memory=True):
        out_.append(model(x.to(DEVICE)).cpu().numpy())
    return np.vstack(out_)

# ---- pretrained + OOF fine-tuned features ---------------------------------
print('pretrained ...')
pre = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
pre.fc = nn.Identity(); pre_feats = extract(pre.to(DEVICE).eval(), df)
del pre; torch.cuda.empty_cache()

ft_feats = np.zeros((N, 2048), np.float32)
for k in sorted(df['fold'].unique()):
    pos = df.index[df['fold'] == k].to_numpy()
    m = models.resnet50()
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, 3))
    m.load_state_dict(torch.load(out(2, f'resnet50_fold{k}.pt', 'models'), map_location=DEVICE))
    m.fc = nn.Identity()
    ft_feats[pos] = extract(m.to(DEVICE).eval(), df.loc[pos])
    print(f'fold {k}: {len(pos)} OOF features'); del m; torch.cuda.empty_cache()

np.save(FEATURES / 'oof_cnn_pretrained.npy', pre_feats)
np.save(FEATURES / 'oof_cnn_finetuned.npy', ft_feats)
df[['stem', 'class_id', 'class_name', 'fold']].to_csv(FEATURES / 'oof_labels.csv', index=False)

# ---- align radiomics (model-independent) ----------------------------------
radio = pd.read_csv(out(5, 'radiomics_selected.csv', 'features'))
rfeat = [c for c in radio.columns if c not in ('stem', 'class_id', 'class_name', 'split')]
ri = radio.set_index('stem')
keep = df['stem'].isin(ri.index).to_numpy()
pre2, ft2 = pre_feats[keep], ft_feats[keep]
d2 = df[keep].reset_index(drop=True)
radio_arr = ri.loc[d2['stem'], rfeat].to_numpy()
y = d2['class_id'].to_numpy()
print(f'samples with all 3 feature sets: {len(d2)} | radiomics dims: {len(rfeat)}')

# ---- clustering (same recipe as 06) ---------------------------------------
def cluster(X, do_pca):
    Xs = StandardScaler().fit_transform(X)
    if do_pca:
        Xs = PCA(n_components=0.95, random_state=SEED).fit_transform(Xs)
    km = KMeans(3, random_state=SEED, n_init=10).fit(Xs)
    return {'n_dim': Xs.shape[1],
            'silhouette': silhouette_score(Xs, km.labels_),
            'ch': calinski_harabasz_score(Xs, km.labels_),
            'ari': adjusted_rand_score(y, km.labels_),
            'nmi': normalized_mutual_info_score(y, km.labels_)}

clus = pd.DataFrame({'CNN_pretrained_OOF': cluster(pre2, True),
                     'CNN_finetuned_OOF': cluster(ft2, True),
                     'Radiomics': cluster(radio_arr, False)}).T
clus.to_csv(RESULTS / 'oof_clustering_metrics.csv')
print('\n=== OOF clustering (K-means) ==='); print(clus.round(4))

# ---- correlation (Spearman, same as 08) -----------------------------------
def spearman_stats(cnn, rad):
    Rc = np.apply_along_axis(rankdata, 0, cnn); Rr = np.apply_along_axis(rankdata, 0, rad)
    Rc = (Rc - Rc.mean(0)) / (Rc.std(0) + 1e-12); Rr = (Rr - Rr.mean(0)) / (Rr.std(0) + 1e-12)
    corr = (Rc.T @ Rr) / len(cnn)
    maxr = np.abs(corr).max(1)
    return {'median_max_r': float(np.median(maxr)), 'max_max_r': float(maxr.max()),
            'frac_gt_0.5': float((maxr > 0.5).mean()), 'n_dims_gt_0.5': int((maxr > 0.5).sum())}

corr = pd.DataFrame({'pretrained_OOF': spearman_stats(pre2, radio_arr),
                     'finetuned_OOF': spearman_stats(ft2, radio_arr)}).T
corr.to_csv(RESULTS / 'oof_correlation_summary.csv')
print('\n=== OOF CNN<->radiomics correlation (Spearman, per-dim max |r|) ==='); print(corr.round(4))
print('\nsaved oof_* files. done.')
