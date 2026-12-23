# -*- coding: utf-8 -*-
"""
03c_oof_features.py — OUT-OF-FOLD CNN features (consistent with the 5-fold model)
================================================================================
For every sample, extract its 2048-d GAP feature using the fold model that did
NOT train on it (its held-out fold). This makes the downstream interpretability
(06 clustering, 08 correlation) consistent with the official patient-wise 5-fold
used for accuracy — no sample's feature comes from a model that saw it.

Overwrites the step-03 feature files so 06/08 run unchanged:
  features/03_cnn_pretrained.npy   (ImageNet pretrained, same for all)
  features/03_cnn_finetuned.npy    (OOF: each row from its held-out fold model)
  features/03_labels.csv           (split='test' for ALL -> 06/08 use all samples)

Run with the 5 fold checkpoints models/02_resnet50_fold{1..5}.pt present.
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

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CLASS_NAMES = ['glioma', 'meningioma', 'pituitary']
IMG, BATCH = 224, 64
# CVIND is resolved by pipeline_config (repo data/cvind.mat, or $MLCN_CVIND).

with h5py.File(ensure_cvind(), 'r') as f:
    key = [k for k in f.keys() if not k.startswith('#')][0]
    fv = np.array(f[key]).ravel().astype(int)
fold_of = {i + 1: int(fv[i]) for i in range(len(fv))}

df = pd.read_csv(SPLIT_PATIENT)
df['crop_path'] = df.apply(
    lambda r: str(PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png"), axis=1)
df = df[df['crop_path'].apply(lambda p: Path(p).exists())].reset_index(drop=True)
df['fold'] = df['prefix'].astype(int).map(fold_of)
df = df.dropna(subset=['fold']).reset_index(drop=True)
df['fold'] = df['fold'].astype(int)
N = len(df)
print(f'N = {N} | per fold: {df["fold"].value_counts().sort_index().to_dict()}')

TF = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406],
                                              [0.229, 0.224, 0.225])])


class DS(Dataset):
    def __init__(self, d): self.d = d.reset_index(drop=True)
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        return TF(Image.open(self.d.iloc[i]['crop_path']).convert('RGB')), 0


@torch.no_grad()
def extract(model, d):
    model.eval(); chunks = []
    for x, _ in DataLoader(DS(d), BATCH, shuffle=False, num_workers=0, pin_memory=True):
        chunks.append(model(x.to(DEVICE)).cpu().numpy())
    return np.vstack(chunks)


# --- pretrained (same weights for all samples) -----------------------------
print('extracting pretrained features ...')
pre = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
pre.fc = nn.Identity(); pre = pre.to(DEVICE).eval()
pre_feats = extract(pre, df)
del pre; torch.cuda.empty_cache()

# --- OOF fine-tuned: each fold's samples via that fold's held-out model -----
ft_feats = np.zeros((N, 2048), np.float32)
for k in sorted(df['fold'].unique()):
    pos = df.index[df['fold'] == k].to_numpy()
    ckpt = out(2, f'resnet50_fold{k}.pt', 'models')
    m = models.resnet50()
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, 3))
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    m.fc = nn.Identity(); m = m.to(DEVICE).eval()
    ft_feats[pos] = extract(m, df.loc[pos])
    print(f'fold {k}: extracted {len(pos)} OOF features (model that did NOT train on them)')
    del m; torch.cuda.empty_cache()

np.save(out(3, 'cnn_pretrained.npy', 'features'), pre_feats)
np.save(out(3, 'cnn_finetuned.npy', 'features'), ft_feats)
lbl = df[['stem', 'class_id', 'class_name', 'fold']].copy()
lbl['split'] = 'test'            # all OOF = held-out -> 06/08 use ALL samples
lbl['row_idx'] = range(N)
lbl.to_csv(out(3, 'labels.csv', 'features'), index=False)
print(f'saved OOF features {ft_feats.shape} + labels (split=test for all). done.')
