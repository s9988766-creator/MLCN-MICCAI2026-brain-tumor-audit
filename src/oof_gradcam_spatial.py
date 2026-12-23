# -*- coding: utf-8 -*-
"""Centering-robust spatial checks for Layer C.
(A) Decompose attention into tumor / peritumoral-ring / far-background fractions
    (CNN vs same-area center disk).
(B) Centroid tracking: does the attention centroid follow the tumor-mask centroid
    when the tumor is slightly off image-center? (a center prior would NOT).
Writes results/oof_gradcam_spatial.csv."""
from pipeline_config import *
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from tqdm.auto import tqdm
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG = 224; C = IMG / 2.0
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
tf = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])
yy, xx = np.ogrid[:IMG, :IMG]


def center_disk(area):
    r = max(1.0, np.sqrt(area / np.pi))
    return ((yy - C) ** 2 + (xx - C) ** 2) <= r * r


def fracs(A, M, peri, bg):
    a = A.sum() + 1e-9
    return (A & M).sum() / a, (A & peri).sum() / a, (A & bg).sum() / a


fold_map = pd.read_csv(FEATURES / 'oof_labels.csv').set_index('stem')['fold'].to_dict()
df = pd.read_csv(SPLIT_PATIENT)
df['crop'] = df.apply(lambda r: PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png", axis=1)
df['mask'] = df.apply(lambda r: PROCESSED / 'masks' / r['class_name'] / f"{r['stem']}.png", axis=1)
df = df[df['crop'].apply(lambda p: p.exists()) & df['mask'].apply(lambda p: p.exists())].reset_index(drop=True)
df['fold'] = df['stem'].map(fold_map)
df = df.dropna(subset=['fold']).reset_index(drop=True); df['fold'] = df['fold'].astype(int)
print('n =', len(df), flush=True)

rows = []
for k in sorted(df['fold'].unique()):
    m = models.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, 3))
    m.load_state_dict(torch.load(out(2, f'resnet50_fold{k}.pt', 'models'), map_location=DEVICE))
    m = m.eval().to(DEVICE)
    cam = GradCAM(model=m, target_layers=[m.layer4[-1]])
    for _, r in tqdm(df[df['fold'] == k].iterrows(), total=(df['fold'] == k).sum(), desc=f'fold{k}', leave=False):
        x = tf(Image.open(r['crop']).convert('RGB')).unsqueeze(0).to(DEVICE)
        M = (np.array(Image.open(r['mask']).convert('L').resize((IMG, IMG), Image.NEAREST)) > 127)
        if M.sum() < 5:
            continue
        with torch.no_grad():
            pred = int(m(x).argmax(1).item())
        cm = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
        cm = cm / (cm.max() + 1e-12)
        A = cm >= 0.5
        if A.sum() == 0:
            continue
        rad = np.sqrt(M.sum() / np.pi)
        dout = distance_transform_edt(~M)
        peri = (~M) & (dout <= rad); bg = (~M) & (dout > rad)
        ft, fp, fb = fracs(A, M, peri, bg)
        dt, dp, db = fracs(center_disk(A.sum()), M, peri, bg)
        ys, xs = np.where(A); ym, xm = np.where(M)
        rows.append({'fold': k, 'correct': int(pred == int(r['class_id'])),
                     'cnn_tumor': ft, 'cnn_peri': fp, 'cnn_bg': fb,
                     'disk_tumor': dt, 'disk_peri': dp, 'disk_bg': db,
                     'attn_off_x': xs.mean() - C, 'attn_off_y': ys.mean() - C,
                     'mask_off_x': xm.mean() - C, 'mask_off_y': ym.mean() - C})
    del cam, m; torch.cuda.empty_cache(); print(f'fold {k} done', flush=True)

R = pd.DataFrame(rows)
R.to_csv(RESULTS / 'oof_gradcam_spatial.csv', index=False)

print('\n=== (A) attention spatial decomposition (mean fraction of attention) ===')
print(f"  {'':12}{'tumor':>8}{'peri':>8}{'far-bg':>8}")
print(f"  {'CNN attn':12}{R.cnn_tumor.mean():8.3f}{R.cnn_peri.mean():8.3f}{R.cnn_bg.mean():8.3f}")
print(f"  {'center disk':12}{R.disk_tumor.mean():8.3f}{R.disk_peri.mean():8.3f}{R.disk_bg.mean():8.3f}")

print('\n=== (B) centroid tracking: corr(attention offset, tumor-mask offset) ===')
cx = np.corrcoef(R.attn_off_x, R.mask_off_x)[0, 1]
cy = np.corrcoef(R.attn_off_y, R.mask_off_y)[0, 1]
print(f'  x-offset corr: {cx:.3f} | y-offset corr: {cy:.3f}')
# attention closer to mask centroid than to image center?
d_center = np.hypot(R.attn_off_x, R.attn_off_y)
d_mask = np.hypot(R.attn_off_x - R.mask_off_x, R.attn_off_y - R.mask_off_y)
print(f'  attn-to-imageCenter dist: {d_center.mean():.1f}px | attn-to-tumorCentroid dist: {d_mask.mean():.1f}px')
print(f'  attention closer to tumor centroid than to image center in {(d_mask < d_center).mean()*100:.1f}% of samples')
print('saved -> results/oof_gradcam_spatial.csv')
