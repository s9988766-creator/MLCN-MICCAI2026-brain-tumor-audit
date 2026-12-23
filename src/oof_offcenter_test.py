# -*- coding: utf-8 -*-
"""Shifted-input localization test (no retraining).
Re-crop each tumor OFF-CENTER from the raw image (tumor placed in a corner,
surroundings filled with real reflected tissue), run its held-out fold model +
Grad-CAM, and check whether the attention FOLLOWS the off-center tumor.
Clean test: a center-fixated model (or a center disk) now MISSES the off-center
tumor; a tumor-tracking model's attention moves with it and beats the center disk.
Writes results/oof_offcenter_test.csv (+ example figure)."""
from pipeline_config import *
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from tqdm.auto import tqdm
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG = 224; C = IMG / 2.0
CN = ['glioma', 'meningioma', 'pituitary']
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
norm = T.Normalize(MEAN, STD)
yy, xx = np.ogrid[:IMG, :IMG]
QUAD = [(0.22, 0.22), (0.78, 0.22), (0.22, 0.78), (0.78, 0.78)]  # tumor corners


def parse_poly(line, W, H):
    p = line.split(); vals = list(map(float, p[1:]))
    if len(vals) == 4:
        xc, yc, w, h = vals
        xs = np.array([xc - w/2, xc + w/2, xc + w/2, xc - w/2]) * W
        ys = np.array([yc - h/2, yc - h/2, yc + h/2, yc + h/2]) * H
    else:
        xs = np.array(vals[0::2]) * W; ys = np.array(vals[1::2]) * H
    return xs, ys


def find_raw(stem):
    for s in ('train', 'valid', 'test'):
        ip = RAW_DATASET / s / 'images' / f'{stem}.jpg'
        lp = RAW_DATASET / s / 'labels' / f'{stem}.txt'
        if ip.exists() and lp.exists():
            return ip, lp
    return None, None


def offcenter(img, xs, ys, fx, fy):
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = max(x2 - x1, 4), max(y2 - y1, 4); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    W, Hh = bw * 3, bh * 3
    pad = int(max(W, Hh)) + 4
    pim = np.pad(img, pad, mode='reflect')
    mk = Image.new('L', (img.shape[1], img.shape[0]), 0)
    ImageDraw.Draw(mk).polygon(list(zip(xs.tolist(), ys.tolist())), fill=255)
    pm = np.pad(np.array(mk), pad, mode='constant')
    X0 = int(round(cx - fx * W)) + pad; Y0 = int(round(cy - fy * Hh)) + pad
    X1 = X0 + int(round(W)); Y1 = Y0 + int(round(Hh))
    return pim[Y0:Y1, X0:X1], pm[Y0:Y1, X0:X1]


def disk(area):
    r = max(1.0, np.sqrt(area / np.pi))
    return ((yy - C) ** 2 + (xx - C) ** 2) <= r * r


def si(A, M):
    inter = float((A & M).sum()); a = float(A.sum()); m = float(M.sum())
    return inter / (a + 1e-9), inter / (a + m - inter + 1e-9)


fold_map = pd.read_csv(FEATURES / 'oof_labels.csv').set_index('stem')['fold'].to_dict()
df = pd.read_csv(SPLIT_PATIENT)
df['fold'] = df['stem'].map(fold_map)
df = df.dropna(subset=['fold']).reset_index(drop=True); df['fold'] = df['fold'].astype(int)
print('n =', len(df), flush=True)

rows = []; examples = []
for k in sorted(df['fold'].unique()):
    m = models.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, 3))
    m.load_state_dict(torch.load(out(2, f'resnet50_fold{k}.pt', 'models'), map_location=DEVICE))
    m = m.eval().to(DEVICE)
    cam = GradCAM(model=m, target_layers=[m.layer4[-1]])
    sub = df[df['fold'] == k].reset_index(drop=True)
    for i, r in tqdm(sub.iterrows(), total=len(sub), desc=f'fold{k}', leave=False):
        ip, lp = find_raw(r['stem'])
        if ip is None:
            continue
        line = next((l for l in lp.read_text().splitlines() if l.strip()), None)
        if not line:
            continue
        img = np.array(Image.open(ip).convert('L'))
        xs, ys = parse_poly(line, img.shape[1], img.shape[0])
        fx, fy = QUAD[i % 4]
        crop, mraw = offcenter(img, xs, ys, fx, fy)
        if crop.size == 0 or mraw.sum() < 25:
            continue
        rgb = np.array(Image.fromarray(crop).convert('RGB').resize((IMG, IMG), Image.BILINEAR)).astype(np.float32) / 255
        M = np.array(Image.fromarray(mraw).resize((IMG, IMG), Image.NEAREST)) > 127
        x = norm(torch.from_numpy(rgb).permute(2, 0, 1)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred = int(m(x).argmax(1).item())
        cm = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
        cm = cm / (cm.max() + 1e-12); A = cm >= 0.5
        if A.sum() == 0:
            continue
        rs, ri = si(A, M); ds, di = si(disk(int(A.sum())), M)
        ay, ax = np.where(A); my, mx = np.where(M)
        rows.append({'fold': k, 'correct': int(pred == int(r['class_id'])),
                     'cnn_spec': rs, 'cnn_iou': ri, 'disk_spec': ds, 'disk_iou': di,
                     'attn_off_x': ax.mean() - C, 'attn_off_y': ay.mean() - C,
                     'mask_off_x': mx.mean() - C, 'mask_off_y': my.mean() - C})
        if len(examples) < 6 and i % 7 == 0:
            examples.append((rgb, cm, M, r['class_name'], CN[pred]))
    del cam, m; torch.cuda.empty_cache(); print(f'fold {k} done', flush=True)

R = pd.DataFrame(rows)
R.to_csv(RESULTS / 'oof_offcenter_test.csv', index=False)


def pf(c):
    g = R.groupby('fold')[c].mean(); return g.mean(), g.std()


print('\n=== OFF-CENTER tumors: CNN attention vs same-area CENTER disk ===')
for c in ['cnn_spec', 'disk_spec', 'cnn_iou', 'disk_iou']:
    mu, sd = pf(c); print(f'  {c:<10} {mu:.4f} +/- {sd:.4f}')
print(f'  CNN spec > disk spec in {(R.cnn_spec > R.disk_spec).mean()*100:.1f}% of samples')
print(f'  CNN iou  > disk iou  in {(R.cnn_iou  > R.disk_iou ).mean()*100:.1f}% of samples')
print('\n=== centroid tracking on LARGE off-center shifts ===')
print(f'  corr(attn_off_x, mask_off_x) = {np.corrcoef(R.attn_off_x, R.mask_off_x)[0,1]:.3f}')
print(f'  corr(attn_off_y, mask_off_y) = {np.corrcoef(R.attn_off_y, R.mask_off_y)[0,1]:.3f}')
dC = np.hypot(R.attn_off_x, R.attn_off_y)
dM = np.hypot(R.attn_off_x - R.mask_off_x, R.attn_off_y - R.mask_off_y)
print(f'  attn closer to OFF-CENTER tumor than to image center in {(dM < dC).mean()*100:.1f}% of samples')
print(f'\nOOD classification accuracy on off-center crops: {R.correct.mean():.4f}')

# example figure
if examples:
    fig, ax = plt.subplots(len(examples), 2, figsize=(5.4, 2.6 * len(examples)))
    if len(examples) == 1:
        ax = ax[None, :]
    for j, (rgb, cm, M, tn, pn) in enumerate(examples):
        ov = show_cam_on_image(rgb, cm, use_rgb=True)
        ax[j, 0].imshow(rgb)
        ax[j, 0].imshow(np.ma.masked_where(~M, M), cmap='autumn', alpha=0.4)
        ax[j, 0].set_title(f'off-center {tn} (mask=red)', fontsize=8)
        ax[j, 1].imshow(ov); ax[j, 1].set_title(f'Grad-CAM (pred {pn})', fontsize=8)
        for a in ax[j]:
            a.axis('off')
    plt.tight_layout(); plt.savefig(RESULTS / 'oof_offcenter_examples.png', dpi=130, bbox_inches='tight')
    print('saved example figure -> oof_offcenter_examples.png')
print('saved -> results/oof_offcenter_test.csv')
