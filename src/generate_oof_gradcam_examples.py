# -*- coding: utf-8 -*-
"""Generate an OOF Grad-CAM++ example figure: one correct sample per class plus
one misclassified-but-tumor-focused sample. Each row: original | Grad-CAM | attn∩mask.
Each sample uses ITS held-out fold model. Saves results/oof_gradcam_examples.png."""
from pipeline_config import *
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG = 224
CN = ['glioma', 'meningioma', 'pituitary']
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
tf = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])

M = pd.read_csv(RESULTS / 'oof_gradcam_metrics.csv')
# pick: highest-specificity correct per class + highest-specificity misclassified
picks = []
for c in CN:
    s = M[(M.class_name == c) & (M.correct == 1)].sort_values('specificity', ascending=False)
    picks.append(s.iloc[0])
mis = M[M.correct == 0].sort_values('specificity', ascending=False)
picks.append(mis.iloc[0])

fold_models = {}
def get_model(k):
    if k not in fold_models:
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, 3))
        m.load_state_dict(torch.load(out(2, f'resnet50_fold{int(k)}.pt', 'models'), map_location=DEVICE))
        fold_models[k] = m.eval().to(DEVICE)
    return fold_models[k]

def paths(row):
    crop = PROCESSED / 'crops' / row['class_name'] / f"{row['stem']}.png"
    mask = PROCESSED / 'masks' / row['class_name'] / f"{row['stem']}.png"
    return crop, mask

n = len(picks)
fig, ax = plt.subplots(n, 3, figsize=(8.4, 2.8 * n))
for i, row in enumerate(picks):
    crop_p, mask_p = paths(row)
    rgb = np.array(Image.open(crop_p).convert('RGB').resize((IMG, IMG), Image.BILINEAR)).astype(np.float32) / 255
    mask = (np.array(Image.open(mask_p).convert('L').resize((IMG, IMG), Image.NEAREST)) > 127).astype(np.float32)
    x = tf(Image.open(crop_p).convert('RGB')).unsqueeze(0).to(DEVICE)
    model = get_model(row['fold'])
    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
    with torch.no_grad():
        pred = int(model(x).argmax(1).item())
    cmap = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
    cmap = cmap / (cmap.max() + 1e-12)
    overlay = show_cam_on_image(rgb, cmap, use_rgb=True)
    attn = (cmap >= 0.5).astype(np.float32)

    tag = (f"{row['class_name']} (spec={row['specificity']:.2f})" if row['correct'] == 1
           else f"misclassified: {row['class_name']}->{CN[pred]} (spec={row['specificity']:.2f})")
    ax[i, 0].imshow(rgb); ax[i, 0].set_title(tag, fontsize=8)
    ax[i, 1].imshow(overlay); ax[i, 1].set_title('Grad-CAM++', fontsize=8)
    ax[i, 2].imshow(rgb)
    ax[i, 2].imshow(np.ma.masked_where(mask == 0, mask), cmap='autumn', alpha=0.35)
    ax[i, 2].imshow(np.ma.masked_where(attn == 0, attn), cmap='winter', alpha=0.45)
    ax[i, 2].set_title('tumor mask (red) cap attention (blue)', fontsize=8)
    for a in ax[i]:
        a.axis('off')
    del cam

plt.tight_layout()
outp = RESULTS / 'oof_gradcam_examples.png'
plt.savefig(outp, dpi=130, bbox_inches='tight')
print('saved ->', outp)
print('picks:', [(r['class_name'], int(r['correct']), round(float(r['specificity']), 3)) for r in picks])
