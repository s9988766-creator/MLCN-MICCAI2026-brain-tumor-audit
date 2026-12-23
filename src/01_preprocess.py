# -*- coding: utf-8 -*-
"""
01_preprocess.py  (CORRECT version: 3x3-grid ROI + polygon ground-truth mask)
=============================================================================
Matches the report's §2.2 preprocessing (NOT the old bbox+Otsu version):

  - ROI = 3x3 grid centre cell: take the polygon's bounding box, expand by
    margin = 2.0 on each side so the ROI spans 3x the tumour bbox in W and H
    (tumour sits in the centre cell, with anatomical context around it).
  - Mask = the dataset's polygon ground-truth segmentation, rasterised with
    PIL ImageDraw.polygon (NOT an Otsu estimate).

Inputs:
  RAW_DATASET/<split>/images/*.jpg
  RAW_DATASET/<split>/labels/*.txt   (YOLO polygon: class x1 y1 x2 y2 ... xn yn)

Outputs:
  PROCESSED/'crops'/{glioma,meningioma,pituitary}/<stem>.png
  PROCESSED/'masks'/{glioma,meningioma,pituitary}/<stem>.png
  out(1,'split.csv','processed')   (stem, class, ORIGINAL folder split, paths)

Note: training uses the PATIENT-DISJOINT split (split_by_patient.csv); this
split.csv just records the original folder split + the crop/mask paths.
"""

# %% [cell 1] imports + config ----------------------------------------------
from pipeline_config import *          # RAW_DATASET, PROCESSED, out()
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

CLASS_NAMES = ['glioma', 'meningioma', 'pituitary']   # pkdarabi data.yaml order
MARGIN = 2.0                                          # ROI = 3x tumour bbox
CROPS_DIR = PROCESSED / 'crops'
MASKS_DIR = PROCESSED / 'masks'
for c in CLASS_NAMES:
    (CROPS_DIR / c).mkdir(parents=True, exist_ok=True)
    (MASKS_DIR / c).mkdir(parents=True, exist_ok=True)
print('RAW_DATASET:', RAW_DATASET, '| exists:', RAW_DATASET.exists())
print('PROCESSED  :', PROCESSED)


# %% [cell 2] helpers --------------------------------------------------------
def parse_polygon(line, W, H):
    """YOLO seg line -> (class_id, xs_px, ys_px). Handles bbox(5) too."""
    p = line.split()
    cls = int(p[0])
    vals = list(map(float, p[1:]))
    if len(vals) == 4:                      # bbox fallback: xc yc w h -> 4 corners
        xc, yc, w, h = vals
        xs = np.array([xc - w/2, xc + w/2, xc + w/2, xc - w/2]) * W
        ys = np.array([yc - h/2, yc - h/2, yc + h/2, yc + h/2]) * H
    else:                                   # polygon: x1 y1 x2 y2 ...
        xs = np.array(vals[0::2]) * W
        ys = np.array(vals[1::2]) * H
    return cls, xs, ys


def roi_box(xs, ys, W, H, margin=MARGIN):
    """3x3-grid ROI: tumour bbox expanded by `margin` on each side, clipped."""
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw = (x2 - x1) / 2 * (1 + margin)
    hh = (y2 - y1) / 2 * (1 + margin)
    return (max(0, int(round(cx - hw))), max(0, int(round(cy - hh))),
            min(W, int(round(cx + hw))), min(H, int(round(cy + hh))))


# %% [cell 3] process every image -------------------------------------------
records, skipped = [], 0
for split in ('train', 'valid', 'test'):
    img_dir = RAW_DATASET / split / 'images'
    lbl_dir = RAW_DATASET / split / 'labels'
    if not img_dir.is_dir():
        continue
    paths = sorted(img_dir.glob('*.*'))
    print(f'[{split}] {len(paths)} images')
    for i, ip in enumerate(paths):
        if ip.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            continue
        lp = lbl_dir / (ip.stem + '.txt')
        if not lp.exists():
            skipped += 1; continue
        line = next((l for l in lp.read_text().splitlines() if l.strip()), None)
        if line is None:
            skipped += 1; continue

        img = np.array(Image.open(ip).convert('L'))
        H, W = img.shape
        cls, xs, ys = parse_polygon(line, W, H)
        X1, Y1, X2, Y2 = roi_box(xs, ys, W, H)
        if X2 - X1 < 16 or Y2 - Y1 < 16:
            skipped += 1; continue

        crop = img[Y1:Y2, X1:X2]
        full_mask = Image.new('L', (W, H), 0)
        ImageDraw.Draw(full_mask).polygon(list(zip(xs.tolist(), ys.tolist())),
                                          fill=255)
        mask = np.array(full_mask)[Y1:Y2, X1:X2]
        if (mask > 0).sum() < 25:
            skipped += 1; continue

        cname = CLASS_NAMES[cls]
        stem = ip.stem
        Image.fromarray(crop).save(CROPS_DIR / cname / f'{stem}.png')
        Image.fromarray(mask).save(MASKS_DIR / cname / f'{stem}.png')
        records.append({'stem': stem, 'class_id': cls, 'class_name': cname,
                        'split': split,
                        'crop_path': str(CROPS_DIR / cname / f'{stem}.png'),
                        'mask_path': str(MASKS_DIR / cname / f'{stem}.png'),
                        'crop_h': crop.shape[0], 'crop_w': crop.shape[1],
                        'mask_area': int((mask > 0).sum())})
        if (i + 1) % 500 == 0:
            print(f'  {split} {i+1}/{len(paths)}')

split_df = pd.DataFrame(records)
split_df.to_csv(out(1, 'split.csv', 'processed'), index=False)
print(f'\nDone: {len(split_df)} crops+masks (skipped {skipped}).')
print('saved split ->', out(1, 'split.csv', 'processed'))


# %% [cell 4] summary --------------------------------------------------------
print('\n=== split x class ===')
print(split_df.groupby(['split', 'class_name']).size().unstack(fill_value=0))
print('\n=== crop size (px) ===')
print(split_df[['crop_h', 'crop_w']].describe().loc[['min', '50%', 'max']])
print('\n=== mask coverage ===')
cov = split_df['mask_area'] / (split_df['crop_h'] * split_df['crop_w'])
print(cov.describe().loc[['min', '50%', 'max']])
