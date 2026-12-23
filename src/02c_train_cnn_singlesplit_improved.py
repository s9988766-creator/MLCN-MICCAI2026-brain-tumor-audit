# -*- coding: utf-8 -*-
"""
02c_train_cnn_singlesplit_improved.py — ablation midpoint
=========================================================
SAME single patient-disjoint split as the 92.19% baseline (split_by_patient.csv
column `split_new`: train/valid/test), but with the SAME 4 tricks used by the
5-fold run:
  (1) WeightedRandomSampler (class balance)
  (2) strong augmentation
  (3) label smoothing 0.1
  (4) test-time augmentation (orig + hflip + vflip)
EPOCHS=18 to match the 5-fold recipe, so the ONLY differences are:
  - vs baseline 0.9219  -> the 4 tricks  (contribution (1): training tricks)
  - vs 5-fold  0.9646   -> single-split vs 5-fold  (contribution (2): split)

Does NOT overwrite the baseline checkpoint. GPU required.
"""
from pipeline_config import *
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.metrics import classification_report, confusion_matrix

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CLASS_NAMES = ['glioma', 'meningioma', 'pituitary']
NUM_CLASSES, IMG, BATCH, EPOCHS = 3, 224, 16, 18
LR, WD, SEED, LS, WORKERS = 1e-4, 1e-4, 42, 0.1, 4

NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG + 32, IMG + 32)),
    transforms.RandomCrop(IMG),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(), transforms.Normalize(*NORM)])
EVAL_TF = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(), transforms.Normalize(*NORM)])


class DS(Dataset):
    def __init__(self, d, tf): self.d = d.reset_index(drop=True); self.tf = tf
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        r = self.d.iloc[i]
        return self.tf(Image.open(r['crop_path']).convert('RGB')), int(r['class_id'])


@torch.no_grad()
def plain_acc(model, loader):
    model.eval(); c = n = 0
    for x, y in loader:
        p = model(x.to(DEVICE)).argmax(1).cpu()
        c += (p == y).sum().item(); n += len(y)
    return c / n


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

    df = pd.read_csv(SPLIT_PATIENT)
    df['split'] = df['split_new']
    df['crop_path'] = df.apply(
        lambda r: str(PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png"), axis=1)
    df = df[df['crop_path'].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    tr = df[df['split'] == 'train'].reset_index(drop=True)
    va = df[df['split'] == 'valid'].reset_index(drop=True)
    te = df[df['split'] == 'test'].reset_index(drop=True)
    print(f'train {len(tr)} | val {len(va)} | test {len(te)}', flush=True)

    cnt = tr['class_id'].value_counts().sort_index().values.astype(float)
    w = (1.0 / cnt)[tr['class_id'].values]
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                    num_samples=len(tr), replacement=True)
    tl = DataLoader(DS(tr, TRAIN_TF), BATCH, sampler=sampler, num_workers=WORKERS,
                    pin_memory=True, persistent_workers=True)
    vl = DataLoader(DS(va, EVAL_TF), BATCH, shuffle=False, num_workers=WORKERS,
                    pin_memory=True, persistent_workers=True)
    el = DataLoader(DS(te, EVAL_TF), BATCH, shuffle=False, num_workers=WORKERS,
                    pin_memory=True, persistent_workers=True)

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, NUM_CLASSES))
    model = model.to(DEVICE)
    crit = nn.CrossEntropyLoss(label_smoothing=LS)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    ckpt = out(2, 'resnet50_singlesplit_improved.pt', 'models')
    best_va = 0.0
    for ep in range(EPOCHS):
        model.train()
        for x, y in tqdm(tl, desc=f'ep{ep+1}/{EPOCHS}', leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); crit(model(x), y).backward(); opt.step()
        sch.step()
        va_acc = plain_acc(model, vl)
        mark = ''
        if va_acc > best_va:
            best_va = va_acc; torch.save(model.state_dict(), ckpt); mark = '  *best*'
        print(f'epoch {ep+1:2d}/{EPOCHS} | val {va_acc:.4f}{mark}', flush=True)

    model.load_state_dict(torch.load(ckpt))
    preds, labels = tta_predict(model, el)
    acc = float(np.mean(np.array(preds) == np.array(labels)))
    rep = classification_report(labels, preds, target_names=CLASS_NAMES, digits=4)
    cm = confusion_matrix(labels, preds)
    summary = (
        'Single patient-disjoint split + WeightedRandomSampler + strong aug + '
        f'label smoothing {LS} + TTA  (EPOCHS={EPOCHS})\n'
        f'best val acc : {best_va:.4f}\n'
        f'TEST accuracy (TTA): {acc:.4f}\n\n' + rep +
        f'\nconfusion (rows=true {CLASS_NAMES}):\n{cm}\n'
        '\n--- ablation ---\n'
        '  baseline single-split (no tricks)      : 0.9219\n'
        f'  single-split + 4 tricks (this run)     : {acc:.4f}   <- (1) tricks\n'
        '  5-fold + 4 tricks (mean)               : 0.9646   <- (2) split\n')
    with open(out(2, 'singlesplit_improved_summary.txt', 'results'), 'w', encoding='utf-8') as fp:
        fp.write(summary)
    print('\n' + summary, flush=True)
    print('done.')


if __name__ == '__main__':
    main()
