# -*- coding: utf-8 -*-
"""Center-prior control for Layer C: because the 3x3 ROI centers the tumor, a
blob placed at the image center trivially overlaps it. For each sample we compare
the REAL Grad-CAM (tau=0.5) against a CENTER DISK OF THE SAME AREA. If the real
attention beats the matched center disk, the tumor-focus is genuine, not a
centering artifact. Writes results/oof_gradcam_centerbaseline.csv."""
from pipeline_config import *
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from tqdm.auto import tqdm
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
tf = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])
yy, xx = np.ogrid[:IMG, :IMG]
C = IMG / 2.0


def center_disk(area):
    r = max(1.0, np.sqrt(area / np.pi))
    return ((yy - C) ** 2 + (xx - C) ** 2) <= r * r


def spec_iou(attn, mask):
    inter = float((attn & mask).sum()); a = float(attn.sum()); m = float(mask.sum())
    return inter / (a + 1e-9), inter / (a + m - inter + 1e-9)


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
    sub = df[df['fold'] == k]
    for _, r in tqdm(sub.iterrows(), total=len(sub), desc=f'fold{k}', leave=False):
        x = tf(Image.open(r['crop']).convert('RGB')).unsqueeze(0).to(DEVICE)
        mask = (np.array(Image.open(r['mask']).convert('L').resize((IMG, IMG), Image.NEAREST)) > 127)
        with torch.no_grad():
            pred = int(m(x).argmax(1).item())
        cm = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
        cm = cm / (cm.max() + 1e-12)
        attn = cm >= 0.5
        area = int(attn.sum())
        if area == 0:
            continue
        rspec, riou = spec_iou(attn, mask)
        dspec, diou = spec_iou(center_disk(area), mask)
        ys, xs = np.where(attn)
        rows.append({'fold': k, 'correct': int(pred == int(r['class_id'])),
                     'real_spec': rspec, 'real_iou': riou,
                     'center_spec': dspec, 'center_iou': diou,
                     'attn_centroid_dist': float(np.hypot(ys.mean() - C, xs.mean() - C))})
    del cam, m; torch.cuda.empty_cache()
    print(f'fold {k} done', flush=True)

R = pd.DataFrame(rows)
R.to_csv(RESULTS / 'oof_gradcam_centerbaseline.csv', index=False)


def pf(col):
    g = R.groupby('fold')[col].mean(); return g.mean(), g.std()


print('\n=== REAL Grad-CAM vs CENTER-DISK (same area), per-fold mean+/-std ===')
for col in ['real_spec', 'center_spec', 'real_iou', 'center_iou']:
    mu, sd = pf(col); print(f'  {col:<13} {mu:.4f} +/- {sd:.4f}')
print(f'\nattn centroid dist from center: {R["attn_centroid_dist"].mean():.1f} px (img {IMG})')
print(f'paired real_spec > center_spec: {(R.real_spec > R.center_spec).mean()*100:.1f}%')
print(f'paired real_iou  > center_iou : {(R.real_iou  > R.center_iou ).mean()*100:.1f}%')
mis = R[R.correct == 0]
print(f'\nmisclassified (n={len(mis)}): real_spec {mis.real_spec.mean():.4f} vs center {mis.center_spec.mean():.4f}'
      f' | real_iou {mis.real_iou.mean():.4f} vs center {mis.center_iou.mean():.4f}')
print('saved -> results/oof_gradcam_centerbaseline.csv')
