# -*- coding: utf-8 -*-
"""
02_train_cnn.py  (reorganized: Drive paths + PATIENT-DISJOINT split)
====================================================================
Fine-tune ResNet50 (ImageNet) for 3-class brain tumor classification, trained
on the PATIENT-DISJOINT split (split_by_patient.csv, column `split_new`) so the
reported accuracy is honest (no patient leakage across train/valid/test).

Inputs  (on Drive, via pipeline_config):
  SPLIT_PATIENT                      split_by_patient.csv (from resplit step)
  PROCESSED/'crops'/{class}/*.png    tumour crops (from step 01)

Outputs (Drive, step-prefixed):
  models/02_resnet50_finetuned_patient.pt   best val-acc checkpoint
  models/02_training_log.csv
  results/02_confusion_matrix.png
  results/02_training_curves.png

GPU REQUIRED.  Run after step 01 (crops) and the resplit step (split csv).
"""

# %% [cell 0] config + GPU ---------------------------------------------------
from pipeline_config import *          # PROJECT, PROCESSED, MODELS, RESULTS, SPLIT_PATIENT, out()
import torch
print(f'PyTorch {torch.__version__} | CUDA {torch.cuda.is_available()}')
if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU: Runtime -> Change runtime type -> T4 GPU.')

# %% [cell 1] imports --------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import confusion_matrix, classification_report

# %% [cell 2] hyperparameters ------------------------------------------------
CLASS_NAMES  = ['glioma', 'meningioma', 'pituitary']   # class_id 0,1,2
NUM_CLASSES, IMG_SIZE, BATCH_SIZE, EPOCHS = 3, 224, 16, 20   # batch 16 fits GTX 1060 6GB
LR, WEIGHT_DECAY, SEED = 1e-4, 1e-4, 42
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = torch.device('cuda')
print('SPLIT_PATIENT:', SPLIT_PATIENT, '| exists:', SPLIT_PATIENT.exists())

# %% [cell 3] load PATIENT-DISJOINT split -----------------------------------
df = pd.read_csv(SPLIT_PATIENT)
# use the patient-disjoint split column produced by the resplit step
df['split'] = df['split_new']
# rebuild crop path from stem + class_name (portable across environments)
df['crop_path'] = df.apply(
    lambda r: str(PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png"), axis=1)
# keep only samples whose crop actually exists (01 may skip a few degenerate ones)
_n0 = len(df)
df = df[df['crop_path'].apply(lambda p: Path(p).exists())].reset_index(drop=True)
if len(df) < _n0:
    print(f'dropped {_n0 - len(df)} samples with no crop on disk')

train_df = df[df['split'] == 'train'].reset_index(drop=True)
val_df   = df[df['split'] == 'valid'].reset_index(drop=True)
test_df  = df[df['split'] == 'test'].reset_index(drop=True)
print(f'(patient-disjoint)  train {len(train_df)} | val {len(val_df)} | test {len(test_df)}')
print('patients per split:',
      {s: df[df.split == s]["pid"].nunique() for s in ("train", "valid", "test")})

# %% [cell 4] dataset --------------------------------------------------------
class TumorDataset(Dataset):
    def __init__(self, d, transform):
        self.df = d.reset_index(drop=True); self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.transform(Image.open(r['crop_path']).convert('RGB')), int(r['class_id'])

# %% [cell 5] loaders + class weights ----------------------------------------
NORM_MEAN, NORM_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)), transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(), transforms.RandomRotation(15),
    transforms.ToTensor(), transforms.Normalize(NORM_MEAN, NORM_STD)])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(), transforms.Normalize(NORM_MEAN, NORM_STD)])

train_loader = DataLoader(TumorDataset(train_df, train_tf), BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=True)   # 0 workers: safe on Windows scripts
val_loader   = DataLoader(TumorDataset(val_df, eval_tf), BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=True)
test_loader  = DataLoader(TumorDataset(test_df, eval_tf), BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=True)

class_counts  = train_df['class_id'].value_counts().sort_index().values.astype(float)
class_weights = torch.tensor(len(train_df) / (NUM_CLASSES * class_counts),
                             dtype=torch.float32, device=DEVICE)
print('train class counts:', dict(zip(CLASS_NAMES, class_counts.astype(int))))

# %% [cell 6] model ----------------------------------------------------------
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
# Sequential(Dropout, Linear) head — must match the loaders in 03/09/09b/07b
model.fc = nn.Sequential(nn.Dropout(0.5),
                         nn.Linear(model.fc.in_features, NUM_CLASSES))
model = model.to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# %% [cell 7] train ----------------------------------------------------------
def run_epoch(loader, train):
    model.train(train)
    tot_loss = correct = n = 0
    for x, y in tqdm(loader, leave=False, desc='train' if train else 'eval'):
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.set_grad_enabled(train):
            logits = model(x); loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        tot_loss += loss.item() * x.size(0)
        correct  += (logits.argmax(1) == y).sum().item(); n += x.size(0)
    return tot_loss / n, correct / n

history = {k: [] for k in ('train_loss', 'train_acc', 'val_loss', 'val_acc', 'lr')}
best_val = 0.0
ckpt = out(2, 'resnet50_finetuned_patient.pt', 'models')
for epoch in range(EPOCHS):
    tr_loss, tr_acc = run_epoch(train_loader, True)
    va_loss, va_acc = run_epoch(val_loader, False)
    scheduler.step()
    for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc,
                              optimizer.param_groups[0]['lr'])):
        history[k].append(v)
    mark = ''
    if va_acc > best_val:
        best_val = va_acc; torch.save(model.state_dict(), ckpt); mark = '  *best*'
    print(f'Epoch {epoch+1:2d}/{EPOCHS} | train {tr_loss:.4f}/{tr_acc:.4f} | '
          f'val {va_loss:.4f}/{va_acc:.4f}{mark}')
pd.DataFrame(history).to_csv(out(2, 'training_log.csv', 'models'), index=False)
print('best val acc:', round(best_val, 4), '| ckpt:', ckpt)

# %% [cell 8] honest test-set evaluation ------------------------------------
model.load_state_dict(torch.load(ckpt)); model.eval()
preds, labels = [], []
with torch.no_grad():
    for x, y in tqdm(test_loader, desc='test'):
        preds.extend(model(x.to(DEVICE)).argmax(1).cpu().tolist())
        labels.extend(y.tolist())
print('\n=== PATIENT-DISJOINT test report (honest) ===')
print(classification_report(labels, preds, target_names=CLASS_NAMES, digits=4))

cm = confusion_matrix(labels, preds)
fig, ax = plt.subplots(figsize=(5.5, 4.8))
ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(CLASS_NAMES); ax.set_yticklabels(CLASS_NAMES)
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i, j], ha='center', va='center',
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
acc = float(np.mean(np.array(preds) == np.array(labels)))
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
ax.set_title(f'Patient-disjoint test (acc = {acc:.4f})')
plt.tight_layout(); plt.savefig(out(2, 'confusion_matrix.png'), dpi=120); plt.show()
print(f'>>> HONEST patient-disjoint test accuracy = {acc:.4f}  '
      f'(compare to the leaky 0.9903)')

# %% [cell 9] curves ---------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4)); ep = range(1, EPOCHS + 1)
ax[0].plot(ep, history['train_loss'], label='train'); ax[0].plot(ep, history['val_loss'], label='val')
ax[0].set_title('Loss'); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(ep, history['train_acc'], label='train'); ax[1].plot(ep, history['val_acc'], label='val')
ax[1].set_title('Accuracy'); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(out(2, 'training_curves.png'), dpi=120); plt.show()
