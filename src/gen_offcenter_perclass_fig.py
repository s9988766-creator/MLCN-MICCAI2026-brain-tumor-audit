# -*- coding: utf-8 -*-
"""One clean off-center example per class (glioma/meningioma/pituitary):
off-center crop with tumor outline + Grad-CAM overlay. Picks the best-tracking
sample per class among candidates. Saves results/offcenter_perclass.png."""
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
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG = 224
CN = ['glioma', 'meningioma', 'pituitary']
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
norm = T.Normalize(MEAN, STD)


def parse_poly(line, W, H):
    vals = list(map(float, line.split()[1:]))
    if len(vals) == 4:
        xc, yc, w, h = vals
        xs = np.array([xc-w/2, xc+w/2, xc+w/2, xc-w/2])*W; ys = np.array([yc-h/2, yc-h/2, yc+h/2, yc+h/2])*H
    else:
        xs = np.array(vals[0::2])*W; ys = np.array(vals[1::2])*H
    return xs, ys


def find_raw(stem):
    for s in ('train', 'valid', 'test'):
        ip = RAW_DATASET/s/'images'/f'{stem}.jpg'; lp = RAW_DATASET/s/'labels'/f'{stem}.txt'
        if ip.exists() and lp.exists():
            return ip, lp
    return None, None


def offcenter(img, xs, ys, fx, fy):
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = max(x2-x1, 4), max(y2-y1, 4); cx, cy = (x1+x2)/2, (y1+y2)/2
    W, Hh = bw*3, bh*3; pad = int(max(W, Hh))+4
    pim = np.pad(img, pad, mode='reflect')
    mk = Image.new('L', (img.shape[1], img.shape[0]), 0)
    ImageDraw.Draw(mk).polygon(list(zip(xs.tolist(), ys.tolist())), fill=255)
    pm = np.pad(np.array(mk), pad, mode='constant')
    X0 = int(round(cx-fx*W))+pad; Y0 = int(round(cy-fy*Hh))+pad
    return pim[Y0:Y0+int(round(Hh)), X0:X0+int(round(W))], pm[Y0:Y0+int(round(Hh)), X0:X0+int(round(W))]


fold_map = pd.read_csv(FEATURES/'oof_labels.csv').set_index('stem')['fold'].to_dict()
df = pd.read_csv(SPLIT_PATIENT)
df['fold'] = df['stem'].map(fold_map)
df = df.dropna(subset=['fold']).reset_index(drop=True); df['fold'] = df['fold'].astype(int)

models_cache = {}
def get_model(k):
    if k not in models_cache:
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, 3))
        m.load_state_dict(torch.load(out(2, f'resnet50_fold{int(k)}.pt', 'models'), map_location=DEVICE))
        models_cache[k] = m.eval().to(DEVICE)
    return models_cache[k]

QUAD = (0.22, 0.22)  # upper-left, consistent for the figure
picks = {}
for c in CN:
    cand = df[df['class_name'] == c].head(25)
    best = None
    for _, r in cand.iterrows():
        ip, lp = find_raw(r['stem'])
        if ip is None:
            continue
        line = next((l for l in lp.read_text().splitlines() if l.strip()), None)
        if not line:
            continue
        img = np.array(Image.open(ip).convert('L'))
        xs, ys = parse_poly(line, img.shape[1], img.shape[0])
        crop, m2 = offcenter(img, xs, ys, *QUAD)
        if crop.size == 0 or m2.sum() < 25:
            continue
        rgb = np.array(Image.fromarray(crop).convert('RGB').resize((IMG, IMG), Image.BILINEAR)).astype(np.float32)/255
        M = np.array(Image.fromarray(m2).resize((IMG, IMG), Image.NEAREST)) > 127
        x = norm(torch.from_numpy(rgb).permute(2, 0, 1)).unsqueeze(0).to(DEVICE)
        model = get_model(r['fold']); cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
        with torch.no_grad():
            pred = int(model(x).argmax(1).item())
        cm = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]; cm = cm/(cm.max()+1e-12)
        A = cm >= 0.5
        tp = ((A & M).sum())/(A.sum()+1e-9)  # tumor fraction
        score = tp + (pred == int(r['class_id']))*0.3
        if best is None or score > best[0]:
            best = (score, rgb, cm, M, CN[pred])
    picks[c] = best
    print(f'{c}: picked (tumor-frac {best[0]:.2f}, pred {best[4]})' if best else f'{c}: none', flush=True)

fig, ax = plt.subplots(2, 3, figsize=(8.4, 5.8))
for j, c in enumerate(CN):
    _, rgb, cm, M, pn = picks[c]
    ov = show_cam_on_image(rgb, cm, use_rgb=True)
    ax[0, j].imshow(rgb); ax[0, j].contour(M, colors='red', linewidths=1.2)
    ax[0, j].set_title(f'off-center {c} (tumor=red)', fontsize=8)
    ax[1, j].imshow(ov); ax[1, j].set_title(f'Grad-CAM (pred {pn})', fontsize=8)
for a in ax.ravel():
    a.axis('off')
plt.tight_layout()
plt.savefig(RESULTS/'offcenter_perclass.png', dpi=140, bbox_inches='tight')
print('saved -> results/offcenter_perclass.png')
