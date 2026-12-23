"""
03_extract_cnn_features.py  (reorganized: Drive paths + PATIENT-DISJOINT split)
==============================================================================
Extract 2048-d CNN feature vectors (the GAP layer output -- i.e., what would
be fed into ResNet50's classifier) for every sample. Produces two parallel
feature sets sharing the same architecture; only the weights differ:

  cnn_pretrained.npy   ImageNet-pretrained ResNet50 (no task-specific training)
  cnn_finetuned.npy    ResNet50 after fine-tuning on this 3-class task (step 02)

Comparing the two answers: does fine-tuning make the features more
task-specific, and how do both relate to radiomics features (step 04+)?

Inputs  (on Drive, via pipeline_config):
  SPLIT_PATIENT                              split_by_patient.csv (resplit step)
  PROCESSED/'crops'/{class}/*.png            tumour crops (from step 01)
  models/02_resnet50_finetuned_patient.pt    (from step 02)

Outputs (Drive, step-prefixed):
  features/03_cnn_pretrained.npy   shape (N, 2048)
  features/03_cnn_finetuned.npy    shape (N, 2048)
  features/03_labels.csv           (stem, class_id, class_name, split, row_idx)
  All rows are aligned with the feature matrix order.

Run order on Colab: cells 0 -> 9 in sequence.
GPU recommended (CPU works but is ~30x slower).
"""

# %% [cell 0] GPU check ------------------------------------------------------
from pipeline_config import *          # PROJECT, PROCESSED, MODELS, FEATURES, SPLIT_PATIENT, out()
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
else:
    print('No GPU detected. Extraction will work on CPU but is slow.')


# %% [cell 1] Imports --------------------------------------------------------
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models


# %% [cell 2] Paths ----------------------------------------------------------
CKPT_PATH = out(2, 'resnet50_finetuned_patient.pt', 'models')

CLASS_NAMES = ['glioma', 'meningioma', 'pituitary']
NUM_CLASSES = 3
IMG_SIZE    = 224
BATCH_SIZE  = 64

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device:        {DEVICE}')
print(f'SPLIT_PATIENT: {SPLIT_PATIENT} (exists: {SPLIT_PATIENT.exists()})')
print(f'CKPT_PATH:     {CKPT_PATH} (exists: {CKPT_PATH.exists()})')

assert SPLIT_PATIENT.exists(), 'Run the resplit step first.'
assert CKPT_PATH.exists(), 'Run step 02 first to produce the fine-tuned checkpoint.'


# %% [cell 3] Load PATIENT-DISJOINT split and rebuild crop paths -------------
df = pd.read_csv(SPLIT_PATIENT)
# use the patient-disjoint split column produced by the resplit step
df['split'] = df['split_new']
df['crop_path'] = df.apply(
    lambda r: str(PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png"),
    axis=1,
)
# keep only samples whose crop exists (01 may skip a few degenerate ones)
df = df[df['crop_path'].apply(lambda p: Path(p).exists())].reset_index(drop=True)
print(f'Total samples to extract features for: {len(df)}')
print(df['class_name'].value_counts())


# %% [cell 4] Dataset (no augmentation -- deterministic inference) -----------
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD  = [0.229, 0.224, 0.225]

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])


class TumorDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['crop_path']).convert('RGB')
        return self.transform(img), int(row['class_id'])


loader = DataLoader(
    TumorDataset(df, eval_tf),
    batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0, pin_memory=True,   # 0 workers: safe on Windows scripts
)
print(f'DataLoader: {len(df)} samples, {len(loader)} batches of size {BATCH_SIZE}')


# %% [cell 5] Feature-extractor helpers --------------------------------------
def make_feature_extractor(weights=None):
    """Return a ResNet50 with fc replaced by Identity so the forward pass
    outputs the 2048-d GAP feature vector instead of class logits."""
    model = models.resnet50(weights=weights)
    model.fc = nn.Identity()
    return model.to(DEVICE).eval()


@torch.no_grad()
def extract(model, loader):
    """Run forward pass over the loader, return (N, 2048) numpy array."""
    feats = []
    for x, _ in tqdm(loader, desc='extract', leave=False):
        x = x.to(DEVICE, non_blocking=True)
        f = model(x).cpu().numpy()
        feats.append(f)
    return np.vstack(feats)


# %% [cell 6] Extract PRETRAINED features ------------------------------------
print('=== Pretrained (ImageNet V2 weights, no fine-tuning) ===')
model_pre = make_feature_extractor(weights=models.ResNet50_Weights.IMAGENET1K_V2)
features_pretrained = extract(model_pre, loader)
out_pre = out(3, 'cnn_pretrained.npy', 'features')
np.save(out_pre, features_pretrained)
print(f'Saved {features_pretrained.shape} -> {out_pre}')
del model_pre
torch.cuda.empty_cache() if torch.cuda.is_available() else None


# %% [cell 7] Extract FINE-TUNED features ------------------------------------
# Load fine-tuned weights (which include a Linear(2048, 3) fc) first, then
# swap fc to Identity so forward returns the 2048-d embedding.
print('=== Fine-tuned (after task-specific training in step 02) ===')
model_ft = models.resnet50()
# Sequential(Dropout, Linear) head — must match the 02 checkpoint that saved it
model_ft.fc = nn.Sequential(nn.Dropout(0.5),
                            nn.Linear(model_ft.fc.in_features, NUM_CLASSES))
model_ft.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
model_ft.fc = nn.Identity()
model_ft = model_ft.to(DEVICE).eval()

features_finetuned = extract(model_ft, loader)
out_ft = out(3, 'cnn_finetuned.npy', 'features')
np.save(out_ft, features_finetuned)
print(f'Saved {features_finetuned.shape} -> {out_ft}')
del model_ft
torch.cuda.empty_cache() if torch.cuda.is_available() else None


# %% [cell 8] Save aligned labels --------------------------------------------
labels_df = df[['stem', 'class_id', 'class_name', 'split']].copy()
labels_df['row_idx'] = range(len(labels_df))
labels_csv = out(3, 'labels.csv', 'features')
labels_df.to_csv(labels_csv, index=False)
print(f'Saved labels {labels_df.shape} -> {labels_csv}')
print('\nRow ordering preview:')
print(labels_df.head())


# %% [cell 9] Sanity checks --------------------------------------------------
print('=== Sanity check ===')
print(f'pretrained  -> shape {features_pretrained.shape}, '
      f'mean {features_pretrained.mean():.3f}, '
      f'std {features_pretrained.std():.3f}, '
      f'range [{features_pretrained.min():.3f}, {features_pretrained.max():.3f}]')
print(f'fine-tuned  -> shape {features_finetuned.shape}, '
      f'mean {features_finetuned.mean():.3f}, '
      f'std {features_finetuned.std():.3f}, '
      f'range [{features_finetuned.min():.3f}, {features_finetuned.max():.3f}]')

# Both come after ReLU, so should be non-negative.
assert (features_pretrained >= 0).all(), 'expected non-negative (post-ReLU)'
assert (features_finetuned   >= 0).all(), 'expected non-negative (post-ReLU)'

# Fraction of zero entries -- expect more sparsity in fine-tuned (it should
# have learned to suppress non-task-relevant channels).
sparsity_pre = float((features_pretrained == 0).mean())
sparsity_ft  = float((features_finetuned == 0).mean())
print(f'\nFraction of zero entries:')
print(f'  pretrained: {sparsity_pre:.3f}')
print(f'  fine-tuned: {sparsity_ft:.3f}   '
      f'(higher is expected -- task-specific channels are active, others suppressed)')

print(f'\nClass distribution:')
print(labels_df['class_name'].value_counts())
print(f'\nSplit distribution:')
print(labels_df['split'].value_counts())
