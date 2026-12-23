"""
02b_train_cnn_densenet.py  (reorganized: Drive paths + PATIENT-DISJOINT split)
=============================================================================
Multi-architecture ablation for the iMIMIC / MLCN submission.
Fine-tune DenseNet-121 (ImageNet pretrained) for 3-class brain tumor classification:
glioma / meningioma / pituitary.

Why DenseNet-121:
  We want to verify that our audit findings (fine-tuning broadens
  radiomic concept alignment, shape -> intensity migration, etc.) are
  not artefacts of ResNet-50 specifically. DenseNet uses *dense* skip
  connections (every layer connects to every subsequent layer) rather
  than the *residual* skip connections of ResNet. Showing the same
  audit pattern on a different architecture family is the strongest
  available evidence that the methodology generalises.

Compared to 02_train_cnn.py (ResNet-50), only three things change:
  - Backbone: resnet50 -> densenet121
  - Final classifier:  model.fc -> model.classifier
  - GAP feature dim:  2048 -> 1024
  - Checkpoint name:  resnet50_finetuned.pt -> densenet121_finetuned.pt

Everything else (data, optimiser, schedule, seed) is held constant so
that any audit-level difference is attributable to architecture rather
than training recipe.

Inputs  (on Drive, via pipeline_config):
  SPLIT_PATIENT                      split_by_patient.csv (from resplit step)
  PROCESSED/'crops'/{class}/*.png    tumour crops (from step 01)

Outputs (Drive, step-prefixed):
  models/02_densenet121_finetuned.pt        best val-acc checkpoint
  models/02_densenet121_training_log.csv
  results/02_densenet121_training_curves.png
"""

# %% [cell 0] GPU check ------------------------------------------------------
from pipeline_config import *          # PROJECT, PROCESSED, MODELS, RESULTS, SPLIT_PATIENT, out()
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
else:
    raise RuntimeError(
        'NO GPU detected. Fine-tuning DenseNet-121 on CPU is impractically '
        'slow. Enable GPU in Colab: Runtime -> Change runtime type -> '
        'Hardware accelerator: T4 GPU.'
    )


# %% [cell 1] Imports --------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm

import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import confusion_matrix, classification_report


# %% [cell 2] Paths & hyperparameters ----------------------------------------
CLASS_NAMES   = ['glioma', 'meningioma', 'pituitary']
NUM_CLASSES   = 3
IMG_SIZE      = 224
BATCH_SIZE    = 32
EPOCHS        = 20
LR            = 1e-4
WEIGHT_DECAY  = 1e-4
SEED          = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f'Device:    {DEVICE}')
print(f'SPLIT_PATIENT: {SPLIT_PATIENT} (exists: {SPLIT_PATIENT.exists()})')

if not SPLIT_PATIENT.exists():
    raise FileNotFoundError(
        f'{SPLIT_PATIENT} not found. Run the resplit step before this script.'
    )


# %% [cell 3] Load PATIENT-DISJOINT split and rebuild crop paths -------------
split_df = pd.read_csv(SPLIT_PATIENT)
# use the patient-disjoint split column produced by the resplit step
split_df['split'] = split_df['split_new']
print(f'split loaded: {len(split_df)} rows')
print(split_df.groupby(['split', 'class_name']).size().unstack(fill_value=0))

CROPS_ROOT = PROCESSED / 'crops'

def build_path(row):
    return str(CROPS_ROOT / row['class_name'] / f"{row['stem']}.png")

split_df['crop_path'] = split_df.apply(build_path, axis=1)
missing = ~split_df['crop_path'].apply(lambda p: Path(p).exists())
if missing.any():
    print(f'WARNING: {missing.sum()} crops missing; dropping.')
    split_df = split_df[~missing].reset_index(drop=True)


# %% [cell 4] Dataset / DataLoader -------------------------------------------
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD  = (0.229, 0.224, 0.225)

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])


class TumorDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tf):
        self.df = df.reset_index(drop=True)
        self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row['crop_path']).convert('RGB')
        return self.tf(img), int(row['class_id'])


train_ds = TumorDataset(split_df[split_df['split'] == 'train'], train_tf)
valid_ds = TumorDataset(split_df[split_df['split'] == 'valid'], eval_tf)
test_ds  = TumorDataset(split_df[split_df['split'] == 'test' ], eval_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True)
valid_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)

print(f'train: {len(train_ds)}  valid: {len(valid_ds)}  test: {len(test_ds)}')


# %% [cell 5] Build DenseNet-121 + class-weighted CE -------------------------
# ---- The only architecture-specific block in this script ----
model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
in_dim = model.classifier.in_features        # 1024 for DenseNet-121
model.classifier = nn.Sequential(
    nn.Dropout(p=0.5),
    nn.Linear(in_dim, NUM_CLASSES),
)
model = model.to(DEVICE)
print(f'Architecture: DenseNet-121 (GAP feature dim = {in_dim})')

# Class weights (inverse frequency) for slightly unbalanced classes
counts = split_df[split_df['split'] == 'train']['class_id'].value_counts().sort_index()
class_w = (counts.sum() / (NUM_CLASSES * counts.values)).astype(np.float32)
class_w_t = torch.tensor(class_w, device=DEVICE)
print(f'Class weights (inverse freq): {dict(zip(CLASS_NAMES, class_w.round(3)))}')

criterion = nn.CrossEntropyLoss(weight=class_w_t)
optimiser = torch.optim.AdamW(model.parameters(), lr=LR,
                              weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=EPOCHS)


# %% [cell 6] Training loop --------------------------------------------------
@torch.no_grad()
def evaluate(loader):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        loss_sum += criterion(out, y).item() * x.size(0)
        correct  += (out.argmax(dim=1) == y).sum().item()
        total    += x.size(0)
    return loss_sum / total, correct / total


history = {'epoch': [], 'train_loss': [], 'train_acc': [],
           'val_loss': [], 'val_acc': []}
best_val_acc = 0.0
ckpt_path    = out(2, 'densenet121_finetuned.pt', 'models')

for epoch in range(1, EPOCHS + 1):
    model.train()
    correct, total, loss_sum = 0, 0, 0.0
    for x, y in tqdm(train_loader, desc=f'epoch {epoch:>2}/{EPOCHS}',
                     leave=False):
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimiser.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimiser.step()
        loss_sum += loss.item() * x.size(0)
        correct  += (out.argmax(dim=1) == y).sum().item()
        total    += x.size(0)
    scheduler.step()

    train_loss = loss_sum / total
    train_acc  = correct / total
    val_loss, val_acc = evaluate(valid_loader)

    history['epoch'].append(epoch)
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    msg = (f'ep {epoch:>2}  train {train_loss:.3f}/{train_acc:.3%}  '
           f'val {val_loss:.3f}/{val_acc:.3%}')
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), ckpt_path)
        msg += '  [best]'
    print(msg)

print(f'\nBest val acc: {best_val_acc:.3%}  ->  {ckpt_path}')
pd.DataFrame(history).to_csv(out(2, 'densenet121_training_log.csv', 'models'),
                              index=False)


# %% [cell 7] Test-set evaluation on best checkpoint -------------------------
model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
test_loss, test_acc = evaluate(test_loader)
print(f'\nTest acc: {test_acc:.3%}  (loss {test_loss:.3f})')


@torch.no_grad()
def predict_all(loader):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        out = model(x).argmax(dim=1).cpu().numpy()
        y_pred.extend(out.tolist())
        y_true.extend(y.numpy().tolist())
    return np.array(y_true), np.array(y_pred)


y_true, y_pred = predict_all(test_loader)
print('\nConfusion matrix:')
print(confusion_matrix(y_true, y_pred))
print('\nClassification report:')
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                            digits=4))


# %% [cell 8] Plot training curves -------------------------------------------
hd = pd.DataFrame(history)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(hd['epoch'], hd['train_loss'], label='train', color='#888')
axes[0].plot(hd['epoch'], hd['val_loss'],   label='val',   color='#c0392b')
axes[0].set_xlabel('epoch'); axes[0].set_ylabel('loss')
axes[0].set_title('DenseNet-121  loss')
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(hd['epoch'], hd['train_acc'], label='train', color='#888')
axes[1].plot(hd['epoch'], hd['val_acc'],   label='val',   color='#c0392b')
axes[1].set_xlabel('epoch'); axes[1].set_ylabel('accuracy')
axes[1].set_title('DenseNet-121  accuracy')
axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
out_fig = out(2, 'densenet121_training_curves.png', 'results')
plt.savefig(out_fig, dpi=150, bbox_inches='tight')
plt.show()
print(f'Saved -> {out_fig}')
print('\n=== Done ===')
