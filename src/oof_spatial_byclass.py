# -*- coding: utf-8 -*-
"""Per-class attention spatial decomposition (tumor / peritumoral / background)
for BOTH centered and off-center crops, OOF. Answers: when the tumor is off-center,
where does each class's attention go? Writes results/oof_spatial_byclass.csv."""
from pipeline_config import *
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from tqdm.auto import tqdm
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG = 224
CN = ['glioma', 'meningioma', 'pituitary']
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
norm = T.Normalize(MEAN, STD)
QUAD = [(0.22, 0.22), (0.78, 0.22), (0.22, 0.78), (0.78, 0.78)]


def to_x(rgb):
    return norm(torch.from_numpy(rgb).permute(2, 0, 1)).unsqueeze(0).to(DEVICE)


def gc(cam, x, c):
    m = cam(input_tensor=x, targets=[ClassifierOutputTarget(c)])[0]
    return (m / (m.max() + 1e-12)) >= 0.5


def decompose(A, M):
    if A.sum() == 0 or M.sum() < 5:
        return np.nan, np.nan, np.nan
    rad = np.sqrt(M.sum() / np.pi)
    dout = distance_transform_edt(~M)
    peri = (~M) & (dout <= rad); bg = (~M) & (dout > rad)
    a = A.sum()
    return (A & M).sum() / a, (A & peri).sum() / a, (A & bg).sum() / a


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
        ip = RAW_DATASET / s / 'images' / f'{stem}.jpg'; lp = RAW_DATASET / s / 'labels' / f'{stem}.txt'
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
    return pim[Y0:Y0 + int(round(Hh)), X0:X0 + int(round(W))], pm[Y0:Y0 + int(round(Hh)), X0:X0 + int(round(W))]


fold_map = pd.read_csv(FEATURES / 'oof_labels.csv').set_index('stem')['fold'].to_dict()
df = pd.read_csv(SPLIT_PATIENT)
df['cropf'] = df.apply(lambda r: PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png", axis=1)
df['maskf'] = df.apply(lambda r: PROCESSED / 'masks' / r['class_name'] / f"{r['stem']}.png", axis=1)
df = df[df['cropf'].apply(lambda p: p.exists()) & df['maskf'].apply(lambda p: p.exists())].reset_index(drop=True)
df['fold'] = df['stem'].map(fold_map)
df = df.dropna(subset=['fold']).reset_index(drop=True); df['fold'] = df['fold'].astype(int)
print('n =', len(df), flush=True)

rows = []
for k in sorted(df['fold'].unique()):
    m = models.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, 3))
    m.load_state_dict(torch.load(out(2, f'resnet50_fold{k}.pt', 'models'), map_location=DEVICE))
    m = m.eval().to(DEVICE); cam = GradCAM(model=m, target_layers=[m.layer4[-1]])
    sub = df[df['fold'] == k].reset_index(drop=True)
    for i, r in tqdm(sub.iterrows(), total=len(sub), desc=f'fold{k}', leave=False):
        rgb = np.array(Image.open(r['cropf']).convert('RGB').resize((IMG, IMG), Image.BILINEAR)).astype(np.float32) / 255
        M = np.array(Image.open(r['maskf']).convert('L').resize((IMG, IMG), Image.NEAREST)) > 127
        x = to_x(rgb)
        with torch.no_grad():
            cp = int(m(x).argmax(1).item())
        ct, cpr, cbg = decompose(gc(cam, x, cp), M)
        ot = opr = obg = np.nan; ocorr = np.nan
        ip, lp = find_raw(r['stem'])
        if ip is not None:
            line = next((l for l in lp.read_text().splitlines() if l.strip()), None)
            if line:
                img = np.array(Image.open(ip).convert('L'))
                xs, ys = parse_poly(line, img.shape[1], img.shape[0])
                fx, fy = QUAD[i % 4]
                c2, m2 = offcenter(img, xs, ys, fx, fy)
                if c2.size and m2.sum() >= 25:
                    rgb2 = np.array(Image.fromarray(c2).convert('RGB').resize((IMG, IMG), Image.BILINEAR)).astype(np.float32) / 255
                    M2 = np.array(Image.fromarray(m2).resize((IMG, IMG), Image.NEAREST)) > 127
                    x2 = to_x(rgb2)
                    with torch.no_grad():
                        op = int(m(x2).argmax(1).item())
                    ot, opr, obg = decompose(gc(cam, x2, op), M2); ocorr = int(op == int(r['class_id']))
        rows.append({'class_name': r['class_name'], 'fold': k,
                     'c_tumor': ct, 'c_peri': cpr, 'c_bg': cbg,
                     'o_tumor': ot, 'o_peri': opr, 'o_bg': obg, 'o_correct': ocorr})
    del cam, m; torch.cuda.empty_cache(); print(f'fold {k} done', flush=True)

R = pd.DataFrame(rows)
R.to_csv(RESULTS / 'oof_spatial_byclass.csv', index=False)

print('\n=== CENTERED: attention decomposition by class (tumor / peri / background) ===')
for c in CN + ['ALL']:
    d = R if c == 'ALL' else R[R.class_name == c]
    print(f"  {c:11} tumor {d.c_tumor.mean():.3f} | peri {d.c_peri.mean():.3f} | bg {d.c_bg.mean():.3f}")
print('\n=== OFF-CENTER: attention decomposition by class (tumor / peri / background) ===')
od = R.dropna(subset=['o_tumor'])
for c in CN + ['ALL']:
    d = od if c == 'ALL' else od[od.class_name == c]
    print(f"  {c:11} tumor {d.o_tumor.mean():.3f} | peri {d.o_peri.mean():.3f} | bg {d.o_bg.mean():.3f}"
          f"  | tumor+peri {d.o_tumor.mean()+d.o_peri.mean():.3f} | acc {d.o_correct.mean():.3f}")
print('\nsaved -> results/oof_spatial_byclass.csv')
