# -*- coding: utf-8 -*-
"""
02_train_cnn_5fold.py  — stronger training on the OFFICIAL patient-wise 5-fold
==============================================================================
  (1) Official Cheng 5-fold (cvind.mat, verified patient-wise).
  (2) Class balancing via WeightedRandomSampler (oversamples meningioma).
  (3) Label smoothing 0.1 + stronger augmentation.
  (4) Test-time augmentation (orig + hflip + vflip).
Reports per-fold acc, mean+/-std, and out-of-fold (OOF) accuracy + per-class.
Each fold model saved.  GPU required.

NOTE: wrapped in `if __name__ == '__main__'` and uses num_workers>0 so the heavy
augmentation runs in parallel worker processes (otherwise the GPU starves).
"""
from pipeline_config import *
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
import h5py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.metrics import classification_report, confusion_matrix

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CLASS_NAMES = ['glioma', 'meningioma', 'pituitary']
NUM_CLASSES, IMG_SIZE, BATCH, EPOCHS = 3, 224, 16, 18
LR, WD, SEED, LS, WORKERS = 1e-4, 1e-4, 42, 0.1, 4
# CVIND is resolved by pipeline_config (repo data/cvind.mat, or $MLCN_CVIND).

NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(), transforms.Normalize(*NORM)])
EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(), transforms.Normalize(*NORM)])


class DS(Dataset):
    def __init__(self, d, tf): self.d = d.reset_index(drop=True); self.tf = tf
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        r = self.d.iloc[i]
        return self.tf(Image.open(r['crop_path']).convert('RGB')), int(r['class_id'])


def build_model():
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, NUM_CLASSES))
    return m.to(DEVICE)


@torch.no_grad()
def tta_predict(model, loader):
    model.eval(); preds, labels = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        p = (torch.softmax(model(x), 1)
             + torch.softmax(model(torch.flip(x, [3])), 1)
             + torch.softmax(model(torch.flip(x, [2])), 1)) / 3
        preds.extend(p.argmax(1).cpu().tolist()); labels.extend(y.tolist())
    return preds, labels


def main():
    assert torch.cuda.is_available(), 'GPU required'
    torch.manual_seed(SEED); np.random.seed(SEED)

    if not CVIND.exists():
        urllib.request.urlretrieve(CVIND_URL, CVIND)
    with h5py.File(CVIND, 'r') as f:
        key = [k for k in f.keys() if not k.startswith('#')][0]
        fold_vec = np.array(f[key]).ravel().astype(int)
    fold_of_idx = {i + 1: int(fold_vec[i]) for i in range(len(fold_vec))}
    print('folds:', sorted(set(fold_vec.tolist())), '| n =', len(fold_vec))

    df = pd.read_csv(SPLIT_PATIENT)
    df['crop_path'] = df.apply(
        lambda r: str(PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png"), axis=1)
    df = df[df['crop_path'].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    df['fold'] = df['prefix'].astype(int).map(fold_of_idx)
    df = df.dropna(subset=['fold']); df['fold'] = df['fold'].astype(int)
    print(f'samples: {len(df)} | per fold: {df["fold"].value_counts().sort_index().to_dict()}')

    oof = df[['stem', 'class_id', 'class_name', 'fold']].copy(); oof['pred'] = -1
    fold_acc = {}

    for k in sorted(df['fold'].unique()):
        tr = df[df['fold'] != k].reset_index(drop=True)
        te = df[df['fold'] == k].reset_index(drop=True)
        cnt = tr['class_id'].value_counts().sort_index().values.astype(float)
        w = (1.0 / cnt)[tr['class_id'].values]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                        num_samples=len(tr), replacement=True)
        tl = DataLoader(DS(tr, TRAIN_TF), BATCH, sampler=sampler, num_workers=WORKERS,
                        pin_memory=True, persistent_workers=True)
        el = DataLoader(DS(te, EVAL_TF), BATCH, shuffle=False, num_workers=WORKERS,
                        pin_memory=True, persistent_workers=True)

        model = build_model()
        crit = nn.CrossEntropyLoss(label_smoothing=LS)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        print(f'\n=== Fold {k}: train {len(tr)} / test {len(te)} ===', flush=True)
        for ep in range(EPOCHS):
            model.train()
            for x, y in tqdm(tl, desc=f'fold{k} ep{ep+1}/{EPOCHS}', leave=False):
                x, y = x.to(DEVICE), y.to(DEVICE)
                opt.zero_grad(); crit(model(x), y).backward(); opt.step()
            sch.step()

        preds, labels = tta_predict(model, el)
        acc = float(np.mean(np.array(preds) == np.array(labels)))
        fold_acc[k] = acc
        oof.loc[oof['fold'] == k, 'pred'] = preds
        torch.save(model.state_dict(), out(2, f'resnet50_fold{k}.pt', 'models'))
        print(f'fold {k} TTA acc = {acc:.4f}', flush=True)

    accs = np.array(list(fold_acc.values()))
    oof_acc = float((oof['pred'] == oof['class_id']).mean())
    rep = classification_report(oof['class_id'], oof['pred'],
                                target_names=CLASS_NAMES, digits=4)
    cm = confusion_matrix(oof['class_id'], oof['pred'])
    oof.to_csv(out(2, '5fold_oof_predictions.csv', 'results'), index=False)

    summary = ('Official patient-wise 5-fold + balanced sampler + label smoothing '
               f'{LS} + strong aug + TTA\n'
               'per-fold acc: ' + ', '.join(f'{k}:{v:.4f}' for k, v in fold_acc.items())
               + f'\nmean +/- std : {accs.mean():.4f} +/- {accs.std():.4f}\n'
               f'OOF accuracy : {oof_acc:.4f}\n\n' + rep
               + f'\nconfusion (rows=true {CLASS_NAMES}):\n{cm}\n'
               + '\n(compare: single-split honest 0.9219 ; leaky 0.9903)\n')
    with open(out(2, '5fold_summary.txt', 'results'), 'w', encoding='utf-8') as fp:
        fp.write(summary)
    print('\n' + summary, flush=True)

    fig, ax = plt.subplots(figsize=(5.2, 4.6)); ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(CLASS_NAMES); ax.set_yticklabels(CLASS_NAMES)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_title(f'5-fold OOF (acc={oof_acc:.4f})')
    ax.set_xlabel('pred'); ax.set_ylabel('true')
    plt.tight_layout(); plt.savefig(out(2, '5fold_confusion.png', 'results'), dpi=120)
    print('done.')


if __name__ == '__main__':
    main()
