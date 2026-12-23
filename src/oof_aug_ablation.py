# -*- coding: utf-8 -*-
"""
oof_aug_ablation.py — does STRONG augmentation lower CNN<->radiomics correlation?
=================================================================================
Controlled A/B on fold-1 (held-out = 542 samples, FIXED). Same training set
(folds 2-5), same WeightedRandomSampler + label smoothing 0.1 + 18 epochs.
ONLY difference = augmentation:
  - STRONG  : rotation20 + affine + colorjitter   (already trained: resnet50_fold1.pt)
  - WEAK    : resize+crop+hflip+rotation15         (baseline-style; trained here)
Then extract fold-1 held-out features from {pretrained, strong, weak} and compare
frac>0.5 / median|r| vs the 19 radiomics. Sample size identical across arms, so any
difference isolates augmentation.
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
from scipy.stats import rankdata

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG, BATCH, EPOCHS, LR, WD, SEED, LS, WORKERS = 224, 16, 18, 1e-4, 1e-4, 42, 0.1, 4
# CVIND is resolved by pipeline_config (repo data/cvind.mat, or $MLCN_CVIND).
NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

WEAK_TF = transforms.Compose([
    transforms.Resize((IMG + 32, IMG + 32)), transforms.RandomCrop(IMG),
    transforms.RandomHorizontalFlip(), transforms.RandomRotation(15),
    transforms.ToTensor(), transforms.Normalize(*NORM)])
EVAL_TF = transforms.Compose([
    transforms.Resize((IMG, IMG)), transforms.ToTensor(), transforms.Normalize(*NORM)])


class DS(Dataset):
    def __init__(self, d, tf): self.d = d.reset_index(drop=True); self.tf = tf
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        r = self.d.iloc[i]
        return self.tf(Image.open(r['crop_path']).convert('RGB')), int(r['class_id'])


@torch.no_grad()
def extract(model, d):
    model.eval(); ch = []
    for x, _ in DataLoader(DS(d, EVAL_TF), BATCH, shuffle=False, num_workers=0, pin_memory=True):
        ch.append(model(x.to(DEVICE)).cpu().numpy())
    return np.vstack(ch)


def frac_gt(cnn, rad):
    Rc = np.apply_along_axis(rankdata, 0, cnn); Rr = np.apply_along_axis(rankdata, 0, rad)
    Rc = (Rc - Rc.mean(0)) / (Rc.std(0) + 1e-12); Rr = (Rr - Rr.mean(0)) / (Rr.std(0) + 1e-12)
    maxr = np.abs((Rc.T @ Rr) / len(cnn)).max(1)
    return float((maxr > 0.5).mean()), float(np.median(maxr)), int((maxr > 0.5).sum())


def main():
    assert torch.cuda.is_available(), 'GPU required'
    torch.manual_seed(SEED); np.random.seed(SEED)

    # fold assignment already saved (avoids h5py, which Application Control blocks)
    fold_map = pd.read_csv(FEATURES / 'oof_labels.csv').set_index('stem')['fold'].to_dict()
    df = pd.read_csv(SPLIT_PATIENT)
    df['crop_path'] = df.apply(
        lambda r: str(PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png"), axis=1)
    df = df[df['crop_path'].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    df['fold'] = df['stem'].map(fold_map)
    df = df.dropna(subset=['fold']).reset_index(drop=True); df['fold'] = df['fold'].astype(int)
    tr = df[df['fold'] != 1].reset_index(drop=True)
    te = df[df['fold'] == 1].reset_index(drop=True)
    print(f'train(folds2-5) {len(tr)} | held-out fold1 {len(te)}', flush=True)

    # --- train WEAK-aug fold-1 model (everything else identical to 5-fold) ---
    cnt = tr['class_id'].value_counts().sort_index().values.astype(float)
    w = (1.0 / cnt)[tr['class_id'].values]
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                    num_samples=len(tr), replacement=True)
    tl = DataLoader(DS(tr, WEAK_TF), BATCH, sampler=sampler, num_workers=WORKERS,
                    pin_memory=True, persistent_workers=True)
    weak = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    weak.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(weak.fc.in_features, 3))
    weak = weak.to(DEVICE)
    crit = nn.CrossEntropyLoss(label_smoothing=LS)
    opt = torch.optim.AdamW(weak.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    for ep in range(EPOCHS):
        weak.train()
        for x, y in tqdm(tl, desc=f'weak ep{ep+1}/{EPOCHS}', leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); crit(weak(x), y).backward(); opt.step()
        sch.step()
        print(f'weak epoch {ep+1}/{EPOCHS} done', flush=True)
    torch.save(weak.state_dict(), out(2, 'resnet50_fold1_weakaug.pt', 'models'))
    weak.fc = nn.Identity()

    # --- strong-aug fold-1 model (already trained) ---
    strong = models.resnet50()
    strong.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(strong.fc.in_features, 3))
    strong.load_state_dict(torch.load(out(2, 'resnet50_fold1.pt', 'models'), map_location=DEVICE))
    strong.fc = nn.Identity(); strong = strong.to(DEVICE)

    # --- pretrained ---
    pre = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    pre.fc = nn.Identity(); pre = pre.to(DEVICE)

    # --- features on the SAME 542 held-out samples ---
    f_pre = extract(pre, te); f_strong = extract(strong, te); f_weak = extract(weak, te)

    radio = pd.read_csv(out(5, 'radiomics_selected.csv', 'features'))
    rfeat = [c for c in radio.columns if c not in ('stem', 'class_id', 'class_name', 'split')]
    ri = radio.set_index('stem')
    keep = te['stem'].isin(ri.index).to_numpy()
    rad = ri.loc[te['stem'][keep], rfeat].to_numpy()

    rows = []
    for name, F in [('pretrained', f_pre), ('weak-aug', f_weak), ('strong-aug', f_strong)]:
        fg, med, n = frac_gt(F[keep], rad)
        rows.append({'model': name, 'frac>0.5': fg, 'median|r|': med, 'n_dims>0.5': n})
    R = pd.DataFrame(rows)
    out_txt = ('AUG ABLATION on fold-1 held-out (n=%d, FIXED across arms)\n' % keep.sum()
               + R.round(4).to_string(index=False)
               + '\n\nIf weak-aug > strong-aug, strong augmentation is the cause of the '
                 'lower 5-fold correlation (CNN made invariant to intensity/rotation).\n')
    with open(out(2, 'aug_ablation_correlation.txt', 'results'), 'w', encoding='utf-8') as fp:
        fp.write(out_txt)
    print('\n' + out_txt, flush=True)
    print('done.')


if __name__ == '__main__':
    main()
