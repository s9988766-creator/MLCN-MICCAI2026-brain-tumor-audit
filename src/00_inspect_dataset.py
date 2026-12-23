# -*- coding: utf-8 -*-
"""
00_inspect_dataset.py
=====================
Purpose: Verify the structure, class labels, and sample distribution of the
         Kaggle brain-tumor YOLO dataset before any preprocessing.

Usage:
  - On Colab:           run cells 0a -> 0c first, then 1 -> 9.
  - On Kaggle Notebook: skip 0a-0c, add the dataset via "+ Add Input", run 1 -> 9.
  - Locally:            skip 0a-0c, place the dataset under ./data/raw, run 1 -> 9.

What this script answers:
  1. What are the actual class names? (glioma/meningioma/pituitary?)
  2. How many images per split, per class?
  3. Are there images with multiple bounding boxes?
  4. What are typical image and bbox sizes?
  5. Are there any negative samples (images with no labels)?

Inputs:
  RAW_DATASET                              the YOLOv8 raw slices (train/valid/test/{images,labels})

Outputs:
  processed/00_inspect_metadata.csv        out(0,'inspect_metadata.csv','processed')
"""

# %% [cell 0a] (Colab only) Confirm GPU is on --------------------------------
# In Colab menu: Runtime -> Change runtime type -> Hardware accelerator: T4 GPU
import torch
print(f'GPU available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'Device name:   {torch.cuda.get_device_name(0)}')
else:
    print('Running on CPU. Fine-tune step will be slow -- enable GPU now.')


# %% [cell 0b] (Colab only) Install kaggle CLI and upload API token ----------
# Steps:
# 1. On kaggle.com -> top-right avatar -> Account -> "Create New API Token".
#    A kaggle.json file is downloaded.
# 2. Run this cell, click "Choose Files", and upload kaggle.json.
# (Skip this cell on Kaggle Notebook or local.)
!pip install -q kaggle
from google.colab import files
files.upload()  # select kaggle.json


# %% [cell 0c] (Colab only) Download and unzip the dataset -------------------
!mkdir -p ~/.kaggle
!mv kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# About 300MB, takes ~10 seconds.
!kaggle datasets download -d pkdarabi/medical-image-dataset-brain-tumor-detection
!unzip -q -o medical-image-dataset-brain-tumor-detection.zip -d /content/dataset
!ls /content/dataset


# %% [cell 1] Imports & environment auto-detection ---------------------------
from pipeline_config import *          # PROJECT, RAW_DATASET, PROCESSED, out()
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# The dataset root is the BrainTumorYolov8 folder on Drive (train/valid/test/{images,labels}).
DATA_ROOT = RAW_DATASET

print(f'DATA_ROOT = {DATA_ROOT}')
print(f'Exists:    {DATA_ROOT.exists()}')
if not DATA_ROOT.exists():
    raise FileNotFoundError(
        'Dataset not found. Check RAW_DATASET in pipeline_config.py points to '
        'the BrainTumorYolov8 folder on Drive.'
    )


# %% [cell 2] Discover folder layout ----------------------------------------
# YOLO datasets typically look like:
#   DATA_ROOT/{train,valid,test}/{images,labels}/
#   DATA_ROOT/data.yaml
# But the exact root path on Kaggle may have an extra nested folder.

def find_yolo_root(root: Path) -> Path:
    """Walk down until we find a folder containing data.yaml or train/."""
    candidates = [root] + [p for p in root.rglob('*') if p.is_dir()]
    for c in candidates[:20]:  # only look a few levels deep
        if (c / 'data.yaml').exists() or (c / 'train').is_dir():
            return c
    return root

ROOT = find_yolo_root(DATA_ROOT)
print(f'YOLO root: {ROOT}')
print('Top-level contents:')
for p in sorted(ROOT.iterdir())[:20]:
    print(f'  {p.name}')


# %% [cell 3] Read data.yaml (the class-name source of truth) ---------------
yaml_path = ROOT / 'data.yaml'
class_names = None
if yaml_path.exists():
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    print('data.yaml contents:')
    for k, v in cfg.items():
        print(f'  {k}: {v}')
    class_names = cfg.get('names', None)
else:
    print('WARNING: data.yaml not found. Will infer classes from labels.')

print(f'\nClass names: {class_names}')


# %% [cell 4] Walk labels, build a master DataFrame -------------------------
# YOLO label format: each line = "class_id x_center y_center width height"
# All coordinates are normalized to [0, 1].

def parse_yolo_label(lbl_file: Path):
    rows = []
    with open(lbl_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                rows.append({
                    'class_id': int(parts[0]),
                    'xc': float(parts[1]),
                    'yc': float(parts[2]),
                    'w':  float(parts[3]),
                    'h':  float(parts[4]),
                })
    return rows

def find_image_for_label(lbl_file: Path, img_dir: Path):
    for ext in ('.jpg', '.jpeg', '.png', '.JPG', '.PNG'):
        cand = img_dir / (lbl_file.stem + ext)
        if cand.exists():
            return cand
    return None

records = []
splits_found = []
for split in ('train', 'valid', 'test', 'val'):
    split_dir = ROOT / split
    if not split_dir.is_dir():
        continue
    splits_found.append(split)
    img_dir = split_dir / 'images'
    lbl_dir = split_dir / 'labels'
    if not (img_dir.is_dir() and lbl_dir.is_dir()):
        print(f'  [skip] {split}: missing images/ or labels/')
        continue

    images = sorted(img_dir.iterdir())
    labels = sorted(lbl_dir.glob('*.txt'))
    print(f'  {split}: {len(images)} images, {len(labels)} label files')

    # Track images that have NO label (potential negative samples)
    labeled_stems = {p.stem for p in labels}
    for img in images:
        if img.stem not in labeled_stems:
            records.append({
                'split': split, 'img_path': str(img), 'class_id': -1,
                'xc': np.nan, 'yc': np.nan, 'w': np.nan, 'h': np.nan,
            })

    for lbl in labels:
        img_path = find_image_for_label(lbl, img_dir)
        if img_path is None:
            continue
        boxes = parse_yolo_label(lbl)
        if not boxes:  # empty label file = negative sample
            records.append({
                'split': split, 'img_path': str(img_path), 'class_id': -1,
                'xc': np.nan, 'yc': np.nan, 'w': np.nan, 'h': np.nan,
            })
        for b in boxes:
            records.append({'split': split, 'img_path': str(img_path), **b})

df = pd.DataFrame(records)
print(f'\nSplits found: {splits_found}')
print(f'Total bbox records (including negatives): {len(df)}')


# %% [cell 5] Class & split distribution ------------------------------------
print('=== Class distribution (across all splits) ===')
class_counts = df['class_id'].value_counts().sort_index()
for cid, n in class_counts.items():
    name = class_names[cid] if (class_names and 0 <= cid < len(class_names)) else \
           ('<no label>' if cid == -1 else f'class_{cid}')
    print(f'  class {cid} ({name}): {n}')

print('\n=== Per-split per-class crosstab ===')
ct = pd.crosstab(df['split'], df['class_id'])
print(ct)


# %% [cell 6] Multi-bbox per image & negative samples -----------------------
boxes_per_image = df[df['class_id'] != -1].groupby('img_path').size()
print(f'Images with bboxes:        {boxes_per_image.shape[0]}')
print(f'Images with multiple bboxes: {(boxes_per_image > 1).sum()}')
print(f'Max bboxes per image:        {boxes_per_image.max() if len(boxes_per_image) else 0}')

n_negative = (df['class_id'] == -1).sum()
print(f'Negative samples (no label): {n_negative}')


# %% [cell 7] Image-size and bbox-size statistics ---------------------------
sample = df[df['class_id'] != -1].sample(min(50, (df['class_id'] != -1).sum()),
                                          random_state=0)
sizes = []
for _, row in sample.iterrows():
    try:
        with Image.open(row['img_path']) as im:
            sizes.append(im.size)  # (w, h)
    except Exception:
        pass
sizes = np.array(sizes)
print(f'Image sizes (sample of {len(sizes)}):')
print(f'  width  -- min={sizes[:,0].min()}, max={sizes[:,0].max()}, '
      f'median={int(np.median(sizes[:,0]))}')
print(f'  height -- min={sizes[:,1].min()}, max={sizes[:,1].max()}, '
      f'median={int(np.median(sizes[:,1]))}')

# bbox size statistics (normalized w*h, area as fraction of image)
bbox_area = (df['w'] * df['h']).dropna()
print(f'\nBbox area (relative to image): '
      f'min={bbox_area.min():.4f}, median={bbox_area.median():.4f}, '
      f'max={bbox_area.max():.4f}')


# %% [cell 8] Visualise random samples per class with bbox overlay ----------
classes_to_show = sorted([c for c in df['class_id'].unique() if c != -1])
n_classes = len(classes_to_show)
n_examples = 3
fig, axes = plt.subplots(n_classes, n_examples,
                         figsize=(4 * n_examples, 4 * n_classes))
if n_classes == 1:
    axes = axes[np.newaxis, :]

for i, cid in enumerate(classes_to_show):
    name = class_names[cid] if (class_names and 0 <= cid < len(class_names)) \
           else f'class_{cid}'
    examples = df[df['class_id'] == cid].sample(
        min(n_examples, (df['class_id'] == cid).sum()), random_state=42)
    for j, (_, row) in enumerate(examples.iterrows()):
        ax = axes[i, j]
        try:
            im = Image.open(row['img_path'])
            W, H = im.size
            ax.imshow(im, cmap='gray')
            # YOLO bbox -> pixel coordinates
            x = (row['xc'] - row['w'] / 2) * W
            y = (row['yc'] - row['h'] / 2) * H
            w_px, h_px = row['w'] * W, row['h'] * H
            rect = patches.Rectangle((x, y), w_px, h_px,
                                     linewidth=2, edgecolor='red',
                                     facecolor='none')
            ax.add_patch(rect)
            ax.set_title(f'{name}\n{Path(row["img_path"]).name}', fontsize=9)
            ax.axis('off')
        except Exception as e:
            ax.text(0.5, 0.5, f'err: {e}', ha='center')
plt.tight_layout()
plt.show()


# %% [cell 9] Final summary & decisions -------------------------------------
print('=' * 60)
print('INSPECTION SUMMARY')
print('=' * 60)
print(f'Classes:           {class_names}')
print(f'Total images:      {df["img_path"].nunique()}')
print(f'Total bboxes:      {(df["class_id"] != -1).sum()}')
print(f'Negative samples:  {n_negative}')
print(f'Multi-bbox images: {(boxes_per_image > 1).sum()}')

# Sanity checks for our research plan
print('\n--- Decisions for next step (01_preprocess) ---')
if class_names and len(class_names) >= 3:
    print(f'OK 3-class classification looks feasible: {class_names}')
else:
    print(f'!! Only {len(class_names) if class_names else "?"} class found. '
          f'Re-check whether multi-class is possible.')

if (boxes_per_image > 1).sum() > 0:
    print('!! Some images have multiple bboxes -> decide policy:')
    print('   (a) treat each bbox as separate sample (recommended)')
    print('   (b) keep only the largest bbox per image')

if n_negative > 0:
    print(f'!! {n_negative} negative samples present -> these are not usable '
          f'for radiomics; will be skipped in 01_preprocess.')

# Save the master metadata so later steps can use it without rescanning.
out_path = out(0, 'inspect_metadata.csv', 'processed')
df.to_csv(out_path, index=False)
print(f'\nMetadata written to: {out_path}')
