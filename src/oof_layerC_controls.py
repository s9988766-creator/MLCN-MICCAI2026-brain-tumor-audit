# -*- coding: utf-8 -*-
"""OOF 5-fold recompute of the Layer-C centering controls + off-center test.
Per sample: pretrained Grad-CAM (centered), tumor-area center disk (centered),
and fine-tuned Grad-CAM on an OFF-CENTER re-crop (with prediction). Fine-tuned
CENTERED metrics come from the existing oof_gradcam_metrics.csv (joined by stem).
Writes results/oof_layerC_controls.csv."""
from pipeline_config import *
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from tqdm.auto import tqdm
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG = 224; C = IMG / 2.0
CN = ['glioma', 'meningioma', 'pituitary']
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
norm = T.Normalize(MEAN, STD)
yy, xx = np.ogrid[:IMG, :IMG]
QUAD = [(0.22, 0.22), (0.78, 0.22), (0.22, 0.78), (0.78, 0.78)]


def to_x(rgb):
    return norm(torch.from_numpy(rgb).permute(2, 0, 1)).unsqueeze(0).to(DEVICE)


def gc(cam, x, cls):
    m = cam(input_tensor=x, targets=[ClassifierOutputTarget(cls)])[0]
    return m / (m.max() + 1e-12)


def si(A, M):
    inter = float((A & M).sum()); a = float(A.sum()); m = float(M.sum())
    return inter / (a + 1e-9), inter / (a + m - inter + 1e-9)


def center_disk(area):
    r = max(1.0, np.sqrt(area / np.pi))
    return ((yy - C) ** 2 + (xx - C) ** 2) <= r * r


def parse_poly(line, W, H):
    vals = list(map(float, line.split()[1:]))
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
    W, Hh = bw * 3, bh * 3; pad = int(max(W, Hh)) + 4
    pim = np.pad(img, pad, mode='reflect')
    mk = Image.new('L', (img.shape[1], img.shape[0]), 0)
    ImageDraw.Draw(mk).polygon(list(zip(xs.tolist(), ys.tolist())), fill=255)
    pm = np.pad(np.array(mk), pad, mode='constant')
    X0 = int(round(cx - fx * W)) + pad; Y0 = int(round(cy - fy * Hh)) + pad
    return pim[Y0:Y0 + int(round(Hh)), X0:X0 + int(round(W))], \
        pm[Y0:Y0 + int(round(Hh)), X0:X0 + int(round(W))]


fold_map = pd.read_csv(FEATURES / 'oof_labels.csv').set_index('stem')['fold'].to_dict()
df = pd.read_csv(SPLIT_PATIENT)
df['cropf'] = df.apply(lambda r: PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png", axis=1)
df['maskf'] = df.apply(lambda r: PROCESSED / 'masks' / r['class_name'] / f"{r['stem']}.png", axis=1)
df = df[df['cropf'].apply(lambda p: p.exists()) & df['maskf'].apply(lambda p: p.exists())].reset_index(drop=True)
df['fold'] = df['stem'].map(fold_map)
df = df.dropna(subset=['fold']).reset_index(drop=True); df['fold'] = df['fold'].astype(int)
print('n =', len(df), flush=True)

pre = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2).eval().to(DEVICE)
pre_cam = GradCAM(model=pre, target_layers=[pre.layer4[-1]])

rows = []
for k in sorted(df['fold'].unique()):
    ftm = models.resnet50(weights=None)
    ftm.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(ftm.fc.in_features, 3))
    ftm.load_state_dict(torch.load(out(2, f'resnet50_fold{k}.pt', 'models'), map_location=DEVICE))
    ftm = ftm.eval().to(DEVICE)
    ft_cam = GradCAM(model=ftm, target_layers=[ftm.layer4[-1]])
    sub = df[df['fold'] == k].reset_index(drop=True)
    for i, r in tqdm(sub.iterrows(), total=len(sub), desc=f'fold{k}', leave=False):
        rgb = np.array(Image.open(r['cropf']).convert('RGB').resize((IMG, IMG), Image.BILINEAR)).astype(np.float32) / 255
        M = np.array(Image.open(r['maskf']).convert('L').resize((IMG, IMG), Image.NEAREST)) > 127
        if M.sum() < 5:
            continue
        x = to_x(rgb)
        with torch.no_grad():
            ppred = int(pre(x).argmax(1).item())
        PA = gc(pre_cam, x, ppred) >= 0.5
        pre_spec, pre_iou = si(PA, M)
        ds, di = si(center_disk(int(M.sum())), M)
        # off-center
        off_spec = off_iou = np.nan; off_correct = np.nan
        ip, lp = find_raw(r['stem'])
        if ip is not None:
            line = next((l for l in lp.read_text().splitlines() if l.strip()), None)
            if line:
                img = np.array(Image.open(ip).convert('L'))
                xs, ys = parse_poly(line, img.shape[1], img.shape[0])
                fx, fy = QUAD[i % 4]
                crop2, m2 = offcenter(img, xs, ys, fx, fy)
                if crop2.size and m2.sum() >= 25:
                    rgb2 = np.array(Image.fromarray(crop2).convert('RGB').resize((IMG, IMG), Image.BILINEAR)).astype(np.float32) / 255
                    M2 = np.array(Image.fromarray(m2).resize((IMG, IMG), Image.NEAREST)) > 127
                    x2 = to_x(rgb2)
                    with torch.no_grad():
                        op = int(ftm(x2).argmax(1).item())
                    A2 = gc(ft_cam, x2, op) >= 0.5
                    off_spec, off_iou = si(A2, M2); off_correct = int(op == int(r['class_id']))
        rows.append({'stem': r['stem'], 'class_name': r['class_name'], 'fold': k,
                     'pre_spec': pre_spec, 'pre_iou': pre_iou, 'disk_spec': ds, 'disk_iou': di,
                     'off_spec': off_spec, 'off_iou': off_iou, 'off_correct': off_correct})
    del ft_cam, ftm; torch.cuda.empty_cache(); print(f'fold {k} done', flush=True)

R = pd.DataFrame(rows)
# join fine-tuned CENTERED metrics
ftm_df = pd.read_csv(RESULTS / 'oof_gradcam_metrics.csv')[['stem', 'specificity', 'iou']]
ftm_df = ftm_df.rename(columns={'specificity': 'ft_spec', 'iou': 'ft_iou'})
R = R.merge(ftm_df, on='stem', how='left')
R.to_csv(RESULTS / 'oof_layerC_controls.csv', index=False)


def m(col, d=R):
    return d[col].mean()


print('\n=== CENTERED: fine-tuned vs pretrained vs center-disk (specificity) ===')
print(f"  fine-tuned : {m('ft_spec'):.3f}   pretrained: {m('pre_spec'):.3f}   center-disk: {m('disk_spec'):.3f}")
print(f"  (IoU)        ft {m('ft_iou'):.3f}   pre {m('pre_iou'):.3f}   disk {m('disk_iou'):.3f}")
print('\n=== per-class specificity (centered) ===')
print(f"  {'class':12}{'fine-tuned':>11}{'pretrained':>11}{'center-disk':>12}")
for c in CN:
    d = R[R.class_name == c]
    print(f"  {c:12}{m('ft_spec', d):>11.3f}{m('pre_spec', d):>11.3f}{m('disk_spec', d):>12.3f}")
print('\n=== OFF-CENTER (fine-tuned) ===')
od = R.dropna(subset=['off_spec'])
print(f"  overall spec {m('off_spec', od):.3f} | iou {m('off_iou', od):.3f} | OOD acc {od['off_correct'].mean():.4f}")
print('  per-class OOD accuracy:')
for c in CN:
    d = od[od.class_name == c]
    print(f"    {c:12} acc {d['off_correct'].mean():.4f}  (spec {d['off_spec'].mean():.3f})")
print('\nsaved -> results/oof_layerC_controls.csv')
