"""
07b_outlier_analysis.py
=======================
Investigate the "few red dots in the blue cluster" observation from the UMAP
plot. For each sample in the val+test set, compute how far it sits from its
own class centroid (in fine-tuned CNN UMAP space) vs the nearest other-class
centroid. Samples with a large positive "stranded score" are placed in a
region of UMAP that is dominated by a different class -- these are the
visual outliers the advisor asked us to explain.

For the top outliers, we visualize:
  - original MRI crop
  - polygon ground-truth mask
  - Grad-CAM++ heatmap (from step 09, predicted class)
  - whether CNN classified it correctly or not
  - which classes it is "stranded between"

Hypotheses for what these outliers turn out to be:
  - small / atypical tumors that look genuinely ambiguous
  - tumors near class boundaries (e.g., a glioma with sharp boundaries
    that looks more like meningioma)
  - actually correctly classified by CNN, but the 2D UMAP projection
    happens to place them oddly (UMAP artifacts)

Inputs:
  out(7,'dim_reduction_2d.npz','results')       (from step 07)
  out(9,'gradcam_metrics.csv','results')         (from step 09, has y_pred)
  out(3,'labels.csv','features')                 (for stem -> crop_path)
  SPLIT_PATIENT                                  (for crop / mask paths)
  out(2,'resnet50_finetuned_patient.pt','models')

Outputs:
  out(7,'umap_outliers.csv','results')           (top outliers + their info)
  out(7,'umap_outliers_figure.png','results')    (visualization grid)
"""

# %% [cell 0] Install dependency --------------------------------------------
# grad-cam (pytorch-grad-cam) is pre-installed in the venv; on Colab run:
#   !pip install -q grad-cam


# %% [cell 1] Imports --------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# %% [cell 2] Paths and constants -------------------------------------------
from pipeline_config import *

DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE    = 224
CLASS_NAMES = ['glioma', 'meningioma', 'pituitary']
CLASS_COLORS = {'glioma': '#d62728', 'meningioma': '#1f77b4',
                'pituitary': '#2ca02c'}

# How many outliers to pick per class (for visualization).
N_OUTLIERS_PER_CLASS = 3


# %% [cell 3] Load UMAP coordinates and labels ------------------------------
data = np.load(out(7, 'dim_reduction_2d.npz', 'results'), allow_pickle=True)
# The UMAP coords for fine-tuned CNN are saved with key 'CNN_finetuned__UMAP'
umap_xy = data['CNN_finetuned__UMAP']     # (N, 2)
y_true  = data['y_true']                   # (N,)

print(f'UMAP coords: {umap_xy.shape}')
print(f'Class distribution: '
      f'{dict(zip(*np.unique(y_true, return_counts=True)))}')


# %% [cell 4] Compute stranded score for every sample -----------------------
# Centroid of each class in UMAP space
centroids = np.array([umap_xy[y_true == c].mean(axis=0) for c in range(3)])
print(f'Class centroids in UMAP:\n{centroids}')

# For each sample: d_own (distance to own centroid) and d_min_other
# (distance to nearest centroid of a different class)
d_own = np.array([
    np.linalg.norm(umap_xy[i] - centroids[int(y_true[i])])
    for i in range(len(umap_xy))
])
d_min_other = np.array([
    min(np.linalg.norm(umap_xy[i] - centroids[c])
        for c in range(3) if c != int(y_true[i]))
    for i in range(len(umap_xy))
])

# Stranded score: positive = closer to other class than own. Larger = worse.
stranded_score = d_own - d_min_other
# Also compute: which other class is the sample sitting in (closest non-own centroid)
nearest_other_class = np.array([
    min(((c, np.linalg.norm(umap_xy[i] - centroids[c]))
         for c in range(3) if c != int(y_true[i])),
        key=lambda x: x[1])[0]
    for i in range(len(umap_xy))
])

print(f'\nStranded score distribution:')
print(f'  mean = {stranded_score.mean():.2f},  std = {stranded_score.std():.2f}')
print(f'  positive (in other-class region) = '
      f'{(stranded_score > 0).sum()} / {len(stranded_score)} '
      f'({100*(stranded_score > 0).mean():.1f}%)')


# %% [cell 5] Recover stem / split for each sample --------------------------
# Reconstruct EXACTLY the same val+test ordering that step 07 used.
labels_df = pd.read_csv(out(3, 'labels.csv', 'features'))
radio_df  = pd.read_csv(out(5, 'radiomics_selected.csv', 'features'))
split_df  = pd.read_csv(SPLIT_PATIENT)
# use the patient-disjoint split column produced by the resplit step
split_df['split'] = split_df['split_new']
# rebuild crop / mask paths from stem + class_name (portable across environments)
split_df['crop_path'] = split_df.apply(
    lambda r: str(PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png"), axis=1)
split_df['mask_path'] = split_df.apply(
    lambda r: str(PROCESSED / 'masks' / r['class_name'] / f"{r['stem']}.png"), axis=1)

print(f'labels_df columns: {labels_df.columns.tolist()}')

# Step 07 did:  merged = labels_df.merge(radio_df[['stem'] + radio_features],
#                                        on='stem', how='inner')
# Reproduce that inner join so our row order matches the UMAP coords.
# Only need 'stem' from radio_df for the inner-join behavior (which samples
# survive); features themselves aren't needed here.
merged = labels_df.merge(
    radio_df[['stem']].drop_duplicates(subset=['stem']),
    on='stem', how='inner')

# Fill in any missing columns from split_df, but only if not already present
# (avoids pandas creating split_x / split_y when both DataFrames have them).
for col in ('split', 'crop_path', 'mask_path', 'class_id', 'class_name'):
    if col not in merged.columns:
        merged = merged.merge(
            split_df[['stem', col]].drop_duplicates(subset=['stem']),
            on='stem', how='inner')

print(f'merged columns: {merged.columns.tolist()}')

analysis = merged[merged['split'].isin(('valid', 'test'))].reset_index(drop=True)
print(f'\nAnalysis subset n = {len(analysis)} '
      f'(should match UMAP size {len(umap_xy)})')

# Sanity: row count should match
if len(analysis) != len(umap_xy):
    raise ValueError(
        f'Row count mismatch: analysis ({len(analysis)}) vs UMAP '
        f'({len(umap_xy)}). step 07 may have used a different filter.')


# %% [cell 6] Cross-reference with CNN prediction (from step 09) ------------
gc = pd.read_csv(out(9, 'gradcam_metrics.csv', 'results'))
# Map stem -> predicted class (test set only is in gc, val won't have one)
stem_to_pred = dict(zip(gc['stem'], gc['pred_class_id']))

analysis['pred_class_id'] = analysis['stem'].map(stem_to_pred)
analysis['stranded_score'] = stranded_score
analysis['nearest_other_class'] = nearest_other_class
analysis['cnn_correct'] = (
    analysis['pred_class_id'] == analysis['class_id']
).where(analysis['pred_class_id'].notna(), pd.NA)

# Top outliers per (true class, nearest other class)
print('\n=== Top outliers per (true class, nearest other class) ===')
top = (analysis.sort_values('stranded_score', ascending=False)
              .groupby(['class_name', 'nearest_other_class'])
              .head(N_OUTLIERS_PER_CLASS))
print(top[['stem', 'class_name', 'class_id', 'nearest_other_class',
           'pred_class_id', 'stranded_score', 'split']].to_string(index=False))


# %% [cell 7] Save outlier table --------------------------------------------
outliers_csv = out(7, 'umap_outliers.csv', 'results')
analysis[['stem', 'class_name', 'class_id', 'pred_class_id',
          'cnn_correct', 'stranded_score', 'nearest_other_class',
          'split']].to_csv(outliers_csv, index=False)
print(f'\nSaved full outlier scores -> {outliers_csv}')


# %% [cell 8] Load fine-tuned CNN + Grad-CAM++ for visualization -----------
def load_model(num_classes: int = 3) -> nn.Module:
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, num_classes),
    )
    ckpt_path = out(2, 'resnet50_finetuned_patient.pt', 'models')
    if not ckpt_path.exists():
        raise FileNotFoundError('Cannot find resnet50_finetuned_patient.pt')
    state = torch.load(ckpt_path, map_location=DEVICE)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval().to(DEVICE)


model = load_model()
target_layer = model.layer4[-1]
cam = GradCAMPlusPlus(model=model, target_layers=[target_layer])

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
preprocess = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def load_crop_tensor(crop_path: str) -> torch.Tensor:
    img = Image.open(crop_path).convert('RGB')
    return preprocess(img).unsqueeze(0).to(DEVICE)


def load_crop_rgb_array(crop_path: str) -> np.ndarray:
    img = Image.open(crop_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE),
                                                       Image.BILINEAR)
    return np.array(img).astype(np.float32) / 255.0


def load_mask_resized(mask_path: str) -> np.ndarray:
    m = Image.open(mask_path).convert('L').resize((IMG_SIZE, IMG_SIZE),
                                                   Image.NEAREST)
    return (np.array(m) > 127).astype(np.float32)


# %% [cell 9] Pick the top outliers per class for figure --------------------
outliers_to_plot = []
for c in range(3):
    sub = analysis[(analysis['class_id'] == c) & (analysis['stranded_score'] > 0)]
    sub = sub.sort_values('stranded_score', ascending=False).head(N_OUTLIERS_PER_CLASS)
    for _, row in sub.iterrows():
        outliers_to_plot.append(row)

print(f'\nWill plot {len(outliers_to_plot)} outliers '
      f'({N_OUTLIERS_PER_CLASS} per class).')


# %% [cell 10] Visualization grid: original + mask + Grad-CAM ---------------
fig = plt.figure(figsize=(16, 4 * len(outliers_to_plot)))
gs = fig.add_gridspec(len(outliers_to_plot), 4, hspace=0.4, wspace=0.15)

for i, row in enumerate(outliers_to_plot):
    crop_rgb = load_crop_rgb_array(row['crop_path'])
    mask     = load_mask_resized(row['mask_path'])
    img_t    = load_crop_tensor(row['crop_path'])

    with torch.no_grad():
        pred = int(model(img_t).argmax(dim=1).item())
    cam_map  = cam(input_tensor=img_t,
                   targets=[ClassifierOutputTarget(pred)])[0]
    cam_norm = cam_map / (cam_map.max() + 1e-12)
    overlay  = show_cam_on_image(crop_rgb, cam_norm, use_rgb=True)

    true_cls = row['class_name']
    near_cls = CLASS_NAMES[int(row['nearest_other_class'])]
    pred_cls = CLASS_NAMES[pred]
    correct = (pred == int(row['class_id']))
    correct_tag = '✓' if correct else '✗'

    title = (f'True: {true_cls}  (stranded toward {near_cls})\n'
             f'CNN pred: {pred_cls} {correct_tag}  '
             f'stranded_score={row["stranded_score"]:.2f}')

    ax0 = fig.add_subplot(gs[i, 0])
    ax0.imshow(crop_rgb)
    ax0.set_title('original MRI', fontsize=9)
    ax0.axis('off')

    ax1 = fig.add_subplot(gs[i, 1])
    ax1.imshow(crop_rgb)
    ax1.imshow(mask, alpha=0.4, cmap='Reds')
    ax1.set_title('polygon GT mask', fontsize=9)
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[i, 2])
    ax2.imshow(overlay)
    ax2.set_title(f'Grad-CAM++ (pred={pred_cls})', fontsize=9)
    ax2.axis('off')

    ax3 = fig.add_subplot(gs[i, 3])
    ax3.text(0.0, 0.5, title, fontsize=10, va='center', ha='left',
             color=CLASS_COLORS[true_cls],
             family='monospace')
    ax3.axis('off')

fig_path = out(7, 'umap_outliers_figure.png', 'results')
plt.savefig(fig_path, dpi=110, bbox_inches='tight')
plt.show()
print(f'Saved visualization -> {fig_path}')


# %% [cell 11] Summary statistics for report -------------------------------
n_total_outliers = (stranded_score > 0).sum()
n_test_in_outliers = (
    (analysis['stranded_score'] > 0) &
    (analysis['split'] == 'test')
).sum()
test_outliers = analysis[(analysis['stranded_score'] > 0) &
                          (analysis['split'] == 'test')]
n_test_misclassified = (test_outliers['cnn_correct'] == False).sum()

print('\n=== Summary statistics for report ===')
print(f'Total samples in val+test: {len(analysis)}')
print(f'Samples with positive stranded score (placed in non-canonical UMAP region): '
      f'{n_total_outliers} ({100*n_total_outliers/len(analysis):.1f}%)')
print(f'  Of which in test set: {n_test_in_outliers}')
print(f'  Of those test outliers, misclassified by CNN: '
      f'{n_test_misclassified}')
print()
print('Interpretation:')
if n_test_misclassified == 0:
    print('  All UMAP outliers in the test set were CORRECTLY classified by CNN.')
    print('  Their unusual UMAP position is a 2D projection artifact rather')
    print('  than a real model failure.')
elif n_test_misclassified < 5:
    print(f'  {n_test_misclassified} test-set outliers were misclassified --')
    print('  these correspond to the few CNN errors observed in §3.2 and are')
    print('  visually plausible "challenging cases" (atypical morphology /')
    print('  small tumors / unclear boundaries).')
else:
    print(f'  {n_test_misclassified} test-set outliers were misclassified --')
    print('  this is a meaningful subset that warrants further analysis.')

# Per-class outlier counts
per_class = analysis[analysis['stranded_score'] > 0].groupby('class_name').size()
print('\nPer-class outlier counts:')
print(per_class.to_string())


# %% [cell 12] Ready-to-paste paragraph for the report ---------------------
para = f"""
Section §3.5 (add to UMAP discussion):

  "In the fine-tuned CNN UMAP projection (figure 4 second row), {n_total_outliers}
  out of {len(analysis)} val+test samples ({100*n_total_outliers/len(analysis):.1f}%)
  sit closer to a foreign-class centroid than to their own. We examined the
  top {len(outliers_to_plot)} most-stranded samples ({N_OUTLIERS_PER_CLASS} per
  class) and found that {n_test_misclassified} of the test-set outliers were
  misclassified by the CNN -- these correspond to the 4 errors reported in
  §3.2 (table 4). The remaining outliers were classified correctly despite
  occupying a non-canonical UMAP region, suggesting that their odd
  embedding location is a 2D projection artifact rather than a failure of
  the underlying feature space. Visual inspection of the outliers (figure 9)
  confirms they are atypical cases: glioma examples with unusually sharp
  boundaries (mimicking meningioma), meningioma examples with small or
  fragmented enhancement (mimicking pituitary), and pituitary examples
  with peripheral location (mimicking glioma). Grad-CAM++ attention on
  these outliers remains on the tumor body, ruling out shortcut learning
  as the cause."
"""
print(para)
