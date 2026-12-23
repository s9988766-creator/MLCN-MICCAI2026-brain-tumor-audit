# -*- coding: utf-8 -*-
"""
oof_gradcam.py — OUT-OF-FOLD Grad-CAM (3rd interpretability layer, 5-fold-consistent)
=====================================================================================
For every sample, compute Grad-CAM with the fold model that did NOT train on it
(its held-out fold), then measure overlap of the binarised attention with the
polygon ground-truth tumour mask (IoU / coverage / specificity, at thr 0.5 & 0.3).
This makes the Grad-CAM evidence consistent with the 5-fold accuracy & the OOF
clustering/correlation. Writes ONLY `oof_`-prefixed files (09 outputs untouched).

Outputs:
  results/oof_gradcam_metrics.csv      (per-sample)
  results/oof_gradcam_summary.csv      (per-class)
  results/oof_gradcam_distribution.png
"""
from pipeline_config import *
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 224
CLASS_NAMES = ['glioma', 'meningioma', 'pituitary']
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
preprocess = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])


def load_crop_tensor(p):
    return preprocess(Image.open(p).convert('RGB')).unsqueeze(0).to(DEVICE)


def load_mask(p):
    m = Image.open(p).convert('L').resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    return (np.array(m) > 127).astype(np.float32)


def build_fold_model(k):
    m = models.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, 3))
    m.load_state_dict(torch.load(out(2, f'resnet50_fold{k}.pt', 'models'), map_location=DEVICE))
    return m.eval().to(DEVICE)


# fold assignment (avoids h5py, which Application Control blocks)
fold_map = pd.read_csv(FEATURES / 'oof_labels.csv').set_index('stem')['fold'].to_dict()
df = pd.read_csv(SPLIT_PATIENT)
df['crop_path'] = df.apply(lambda r: str(PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png"), axis=1)
df['mask_path'] = df.apply(lambda r: str(PROCESSED / 'masks' / r['class_name'] / f"{r['stem']}.png"), axis=1)
df = df[df['crop_path'].apply(lambda p: Path(p).exists()) &
        df['mask_path'].apply(lambda p: Path(p).exists())].reset_index(drop=True)
df['fold'] = df['stem'].map(fold_map)
df = df.dropna(subset=['fold']).reset_index(drop=True); df['fold'] = df['fold'].astype(int)
print(f'samples with crop+mask+fold: {len(df)}', flush=True)


def overlap(cam_norm, mask, thr):
    att = (cam_norm >= thr).astype(np.float32)
    inter = float((att * mask).sum())
    union = float(((att + mask) > 0).sum())
    a, m = float(att.sum()), float(mask.sum())
    return inter / (union + 1e-12), inter / (m + 1e-12), inter / (a + 1e-12)


records = []
for k in sorted(df['fold'].unique()):
    model = build_fold_model(k)
    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
    sub = df[df['fold'] == k]
    for _, row in tqdm(sub.iterrows(), total=len(sub), desc=f'fold{k} Grad-CAM', leave=False):
        img = load_crop_tensor(row['crop_path'])
        mask = load_mask(row['mask_path'])
        with torch.no_grad():
            pred = int(model(img).argmax(1).item())
        cam_map = cam(input_tensor=img, targets=[ClassifierOutputTarget(pred)])[0]
        cam_norm = cam_map / (cam_map.max() + 1e-12)
        iou5, cov5, spec5 = overlap(cam_norm, mask, 0.5)
        iou3, cov3, spec3 = overlap(cam_norm, mask, 0.3)
        records.append({'stem': row['stem'], 'class_name': row['class_name'],
                        'class_id': int(row['class_id']), 'fold': k,
                        'pred_class_id': pred, 'correct': int(pred == int(row['class_id'])),
                        'iou': iou5, 'coverage': cov5, 'specificity': spec5,
                        'iou_t5': iou5, 'iou_t3': iou3, 'coverage_t5': cov5,
                        'coverage_t3': cov3, 'specificity_t5': spec5, 'specificity_t3': spec3})
    del model, cam; torch.cuda.empty_cache()
    print(f'fold {k}: {len(sub)} samples done', flush=True)

M = pd.DataFrame(records)
M.to_csv(RESULTS / 'oof_gradcam_metrics.csv', index=False)

summary = M.groupby('class_name').agg(
    n=('iou', 'size'), iou_mean=('iou', 'mean'), iou_median=('iou', 'median'),
    iou_std=('iou', 'std'), coverage_mean=('coverage', 'mean'),
    specificity_mean=('specificity', 'mean')).round(4)
summary.to_csv(RESULTS / 'oof_gradcam_summary.csv')

print('\n=== OOF Grad-CAM by class ==='); print(summary.to_string())
print('\n=== OOF Grad-CAM overall ===')
print(f'  mean IoU         : {M["iou"].mean():.4f}')
print(f'  mean Coverage    : {M["coverage"].mean():.4f}')
print(f'  mean Specificity : {M["specificity"].mean():.4f}')
print(f'  frac IoU>=0.5    : {(M["iou"] >= 0.5).mean():.4f}')
print(f'  (single-split 09 reference: mean IoU 0.365)')

# distribution plot
COL = {'glioma': '#d62728', 'meningioma': '#1f77b4', 'pituitary': '#2ca02c'}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
for c in CLASS_NAMES:
    ax[0].hist(M.loc[M.class_name == c, 'iou'], bins=20, alpha=0.55, label=c, color=COL[c])
ax[0].axvline(M['iou'].mean(), color='k', ls='--', lw=1, label=f"mean={M['iou'].mean():.3f}")
ax[0].set_xlabel('IoU (Grad-CAM cap mask)'); ax[0].set_ylabel('# samples')
ax[0].set_title('(a) OOF IoU distribution'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
bp = ax[1].boxplot([M.loc[M.class_name == c, 'iou'].values for c in CLASS_NAMES],
                   tick_labels=CLASS_NAMES, patch_artist=True)
for patch, c in zip(bp['boxes'], CLASS_NAMES):
    patch.set_facecolor(COL[c]); patch.set_alpha(0.55)
ax[1].set_ylabel('IoU'); ax[1].set_title('(b) OOF IoU by class'); ax[1].grid(alpha=0.3, axis='y')
plt.tight_layout(); plt.savefig(RESULTS / 'oof_gradcam_distribution.png', dpi=130, bbox_inches='tight')
print('\nsaved oof_gradcam_* files. done.')
