"""
03b_extract_features_densenet.py  (reorganized: Drive paths + PATIENT-DISJOINT split)
====================================================================================
Extract pretrained vs fine-tuned DenseNet-121 GAP features for the
multi-architecture audit.

Architecture-specific notes
---------------------------
DenseNet-121 internally does
    features (the convolutional stack ending at norm5)
    -> ReLU -> AdaptiveAvgPool2d((1,1)) -> flatten
    -> classifier (Linear from 1024 -> 1000 by default)

Replacing `model.classifier` with `nn.Identity()` therefore gives a
1024-D GAP feature vector (this is the analogue of ResNet-50's 2048-D
GAP layer).

Outputs are saved with an *_densenet suffix so the original ResNet-50
features (cnn_pretrained.npy, cnn_finetuned.npy) are NOT overwritten.

Inputs  (on Drive, via pipeline_config):
  SPLIT_PATIENT                              split_by_patient.csv (resplit step)
  PROCESSED/'crops'/{class}/*.png            tumour crops (from step 01)
  models/02_densenet121_finetuned.pt         (from step 02b)

Outputs (Drive, step-prefixed):
  features/03_cnn_pretrained_densenet.npy   (N, 1024)
  features/03_cnn_finetuned_densenet.npy    (N, 1024)
  features/03_labels.csv                    (already created by 03;
                                             recreated for safety)
"""

# %% [cell 0] GPU check ------------------------------------------------------
from pipeline_config import *          # PROJECT, PROCESSED, MODELS, FEATURES, SPLIT_PATIENT, out()
import torch
print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')


# %% [cell 1] Imports & paths ------------------------------------------------
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models


CROPS_ROOT = PROCESSED / 'crops'
CKPT_PATH  = out(2, 'densenet121_finetuned.pt', 'models')
assert CKPT_PATH.exists(), \
    f'{CKPT_PATH} missing — run 02b_train_cnn_densenet.py first.'

NUM_CLASSES = 3
IMG_SIZE    = 224
BATCH_SIZE  = 32
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# %% [cell 2] Load PATIENT-DISJOINT split + rebuild paths --------------------
df = pd.read_csv(SPLIT_PATIENT)
# use the patient-disjoint split column produced by the resplit step
df['split'] = df['split_new']
df['crop_path'] = df.apply(
    lambda r: str(CROPS_ROOT / r['class_name'] / f'{r["stem"]}.png'), axis=1)
df = df[df['crop_path'].apply(lambda p: Path(p).exists())] \
       .reset_index(drop=True)
df['row_idx'] = df.index
print(f'Aligned samples: {len(df)}')


# %% [cell 3] DataLoader (deterministic, no augmentation) --------------------
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD  = (0.229, 0.224, 0.225)
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])


class TumorDataset(Dataset):
    def __init__(self, df, tf):
        self.df, self.tf = df.reset_index(drop=True), tf
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row['crop_path']).convert('RGB')
        return self.tf(img), int(row['class_id'])


loader = DataLoader(TumorDataset(df, eval_tf), batch_size=BATCH_SIZE,
                    shuffle=False, num_workers=2, pin_memory=True)
print(f'DataLoader: {len(df)} samples, {len(loader)} batches')


# %% [cell 4] Feature-extractor helper ---------------------------------------
def make_densenet_extractor(weights=None):
    """DenseNet-121 with `classifier` replaced by Identity, so forward
    returns the 1024-D GAP feature vector."""
    m = models.densenet121(weights=weights)
    m.classifier = nn.Identity()
    return m.to(DEVICE).eval()


@torch.no_grad()
def extract(model, loader, dim_label=''):
    feats = []
    for x, _ in tqdm(loader, desc=f'extract {dim_label}', leave=False):
        x = x.to(DEVICE, non_blocking=True)
        feats.append(model(x).cpu().numpy())
    return np.vstack(feats)


# %% [cell 5] Extract PRETRAINED DenseNet features ---------------------------
print('=== Pretrained DenseNet-121 (ImageNet V1 weights) ===')
model_pre = make_densenet_extractor(
    weights=models.DenseNet121_Weights.IMAGENET1K_V1)
features_pre = extract(model_pre, loader, dim_label='pretrained')
out_pre = out(3, 'cnn_pretrained_densenet.npy', 'features')
np.save(out_pre, features_pre)
print(f'Saved {features_pre.shape} -> {out_pre}')
del model_pre
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# %% [cell 6] Extract FINE-TUNED DenseNet features ---------------------------
print('=== Fine-tuned DenseNet-121 (after 02b training) ===')
# Reconstruct the model exactly as 02b saved it, then swap classifier.
model_ft = models.densenet121()
in_dim   = model_ft.classifier.in_features          # 1024
model_ft.classifier = nn.Sequential(
    nn.Dropout(p=0.5),
    nn.Linear(in_dim, NUM_CLASSES),
)
model_ft.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
model_ft.classifier = nn.Identity()
model_ft = model_ft.to(DEVICE).eval()

features_ft = extract(model_ft, loader, dim_label='fine-tuned')
out_ft = out(3, 'cnn_finetuned_densenet.npy', 'features')
np.save(out_ft, features_ft)
print(f'Saved {features_ft.shape} -> {out_ft}')
del model_ft
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# %% [cell 7] (Re-)save aligned labels.csv -----------------------------------
labels_df = df[['stem', 'class_name', 'class_id', 'split', 'row_idx']].copy()
out_lbl = out(3, 'labels.csv', 'features')
labels_df.to_csv(out_lbl, index=False)
print(f'Saved {len(labels_df)} aligned labels -> {out_lbl}')

print('\n=== Done. ===')
print('Next: swap feature files and rerun downstream analysis. See')
print('      `notebooks/README_densenet_pipeline.md` for the exact commands.')
