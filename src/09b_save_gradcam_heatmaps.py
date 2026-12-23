"""
09b_save_gradcam_heatmaps.py
============================
Re-runs Grad-CAM++ inference on all 308 test samples and SAVES the
raw heatmaps as `.npy` files.  No retraining required — this is pure
inference on the already-trained ResNet-50 checkpoint.

WHY THIS SCRIPT EXISTS
----------------------
The original 09_gradcam_analysis.py computed IoU / coverage /
specificity but did NOT persist the heatmaps themselves.  Without the
heatmaps:
  - 08c's shuffled-mask baseline cannot run
  - Fine-tuned pointing-game accuracy is missing (NaN in 08c table)
  - Any future attention re-analysis (multi-layer Grad-CAM, SHAP, etc.)
    requires re-running 09 from scratch

By saving heatmaps once we unlock all downstream attention analyses
without paying the GPU cost again.

Inputs
------
  out(2,'resnet50_finetuned_patient.pt','models')
  SPLIT_PATIENT               (patient-disjoint split; split_new, n=308 test)
  PROCESSED/'crops'/*/*.png   (224×224 cropped ROIs)

Outputs
-------
  RESULTS/'gradcam_heatmaps'/<stem>.npy  ← one float32 (224, 224) per test sample
  out(9,'gradcam_metrics_v2.csv','results')  ← same as 09's output + new `pointing` column

Runtime: ~10 minutes on Colab T4 (308 forward + backward passes).
"""

# %% [cell 1] Imports --------------------------------------------------------
from pipeline_config import *
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torchvision import models, transforms
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# %% [cell 2] Paths ----------------------------------------------------------
HEAT_DIR = RESULTS / 'gradcam_heatmaps'
HEAT_DIR.mkdir(exist_ok=True)

CKPT = out(2, 'resnet50_finetuned_patient.pt', 'models')
assert CKPT.exists(), f'Need {CKPT} from 02_train_cnn'

CLASS_NAMES = ['glioma', 'meningioma', 'pituitary']
NUM_CLASSES = 3
IMG_SIZE    = 224
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')


# %% [cell 3] Build model + Grad-CAM++ ---------------------------------------
model = models.resnet50()
model.fc = nn.Sequential(
    nn.Dropout(p=0.5),
    nn.Linear(model.fc.in_features, NUM_CLASSES),
)
model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
model = model.to(DEVICE).eval()

target_layer = model.layer4[-1]
cam = GradCAMPlusPlus(model=model, target_layers=[target_layer])
print('GradCAM++ ready on ResNet-50 layer4')


# %% [cell 4] Preprocess + load mask helpers ---------------------------------
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD  = (0.229, 0.224, 0.225)
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])


def load_image_tensor(crop_path: str) -> torch.Tensor:
    img = Image.open(crop_path).convert('RGB')
    return preprocess(img).unsqueeze(0).to(DEVICE)


def load_mask_224(mask_path: str) -> np.ndarray:
    m = Image.open(mask_path).convert('L').resize(
        (IMG_SIZE, IMG_SIZE), Image.NEAREST)
    return (np.array(m) > 127).astype(np.uint8)


def metrics_for_heatmap(heat: np.ndarray, mask: np.ndarray) -> dict:
    out = {}
    for thr in (0.3, 0.5):
        att = (heat > thr).astype(np.uint8)
        inter = int(np.logical_and(att, mask).sum())
        union = int(np.logical_or (att, mask).sum())
        att_area  = int(att.sum())
        mask_area = int(mask.sum())
        suf = f't{int(thr*10)}'
        out[f'iou_{suf}']         = (inter / union)     if union     else 0.0
        out[f'coverage_{suf}']    = (inter / mask_area) if mask_area else 0.0
        out[f'specificity_{suf}'] = (inter / att_area)  if att_area  else 0.0
    # Pointing-game (threshold-free)
    peak = np.unravel_index(int(np.argmax(heat)), heat.shape)
    out['pointing'] = float(mask[peak] > 0)
    # Soft IoU (continuous)
    out['soft_iou'] = float((heat * mask).sum() /
                            (heat.sum() + mask.sum() - (heat * mask).sum()
                             + 1e-12))
    return out


# %% [cell 5] Main loop: run Grad-CAM++ and save -----------------------------
df = pd.read_csv(SPLIT_PATIENT)
# use the patient-disjoint split column produced by the resplit step
df['split'] = df['split_new']
# rebuild crop/mask paths from stem + class_name (portable across environments)
df['crop_path'] = df.apply(
    lambda r: str(PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png"), axis=1)
df['mask_path'] = df.apply(
    lambda r: str(PROCESSED / 'masks' / r['class_name'] / f"{r['stem']}.png"), axis=1)
df_test = df[df['split'] == 'test'].reset_index(drop=True)
print(f'Test samples: {len(df_test)}')

records = []
for _, row in tqdm(df_test.iterrows(), total=len(df_test),
                   desc='gradcam'):
    img_t = load_image_tensor(row['crop_path'])
    with torch.no_grad():
        logits = model(img_t)
        pred = int(logits.argmax(dim=1).item())

    target = ClassifierOutputTarget(pred)
    grayscale_cam = cam(input_tensor=img_t, targets=[target])[0]   # (224, 224)
    heat = grayscale_cam / (grayscale_cam.max() + 1e-12)

    # ── Save heatmap ──
    np.save(HEAT_DIR / f'{row["stem"]}.npy', heat.astype(np.float32))

    # ── Compute metrics ──
    mask = load_mask_224(row['mask_path'])
    rec = {
        'stem':       row['stem'],
        'class_id':   int(row['class_id']),
        'class_name': row['class_name'],
        'pred_class_id': pred,
        'pred_class_name': CLASS_NAMES[pred],
        'correct':    int(pred == int(row['class_id'])),
    }
    rec.update(metrics_for_heatmap(heat, mask))
    records.append(rec)


# %% [cell 6] Save updated metrics csv ---------------------------------------
out_df = pd.DataFrame(records)
out_csv = out(9, 'gradcam_metrics_v2.csv', 'results')
out_df.to_csv(out_csv, index=False)
print(f'Saved {len(out_df)} samples -> {out_csv}')
print(f'Heatmaps saved to {HEAT_DIR}/  ({len(out_df)} files, ~6 MB total)')

print('\nSanity check — overall means:')
for col in ('iou_t5', 'iou_t3', 'coverage_t3', 'specificity_t5',
            'pointing', 'soft_iou'):
    print(f'  {col:<18} {out_df[col].mean():.4f}')

print('\n=== Done. ===')
print('Next: re-run 08c_gradcam_baselines.py — the fine_tuned pointing')
print('column will now be populated; shuffled-mask baseline will also be')
print('runnable (heatmaps available in results/gradcam_heatmaps/).')
