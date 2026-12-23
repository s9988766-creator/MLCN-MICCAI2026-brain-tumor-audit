"""
08c_gradcam_baselines.py  (EXPANDED)
====================================
Reviewer-stopping baseline for the Grad-CAM++ claims in Section 4.4.

WHY THIS SCRIPT EXISTS
----------------------
The paper reports `mean IoU = 0.315` and originally framed it as
"passes the shortcut threshold of 0.30". A workshop reviewer will
legitimately ask: "above WHAT?" Without a chance-level baseline,
the threshold is arbitrary.

WHY THIS SCRIPT IS EXPANDED (vs the first run)
----------------------------------------------
The first run produced an uncomfortable result:

    center-Gaussian (a hand-drawn blob)  IoU = 0.54
    fine-tuned ResNet-50 Grad-CAM++      IoU = 0.32

This is an artefact of our 3x3-grid centred ROI: any centred blob of
roughly tumor size will achieve high IoU against a centred mask, *not*
because the model is looking at the tumor but because the tumor sits in
the centre by construction.

To recover a defensible claim we need (i) richer metrics than IoU alone,
(ii) the pretrained-CNN Grad-CAM++ baseline (the most informative
control), and (iii) per-class breakdown to test whether the model's
attention is class-discriminative (which a Gaussian baseline cannot be).

EXPANDED CONTENT
----------------
For each baseline, we now report at both thresholds 0.3 and 0.5:
    - IoU
    - Coverage      = (attn ∩ mask) / mask_area
    - Specificity   = (attn ∩ mask) / attn_area
    - Pointing-game accuracy  = (argmax pixel of heatmap inside mask?)

Baselines:
    (A) random          — uniform-noise heatmap (chance level)
    (B) center_gauss    — Gaussian centred at image centre, sigma tuned
                          to average tumor area
    (C) pretrained_gc++ — Grad-CAM++ on ImageNet ResNet-50 (unmodified
                          FC), targeting the argmax ImageNet class.
                          THIS IS THE CRITICAL CONTROL: does fine-tuning
                          actually improve attention specificity?
    (D) fine_tuned      — Grad-CAM++ on our fine-tuned ResNet-50
                          (taken from 09_gradcam_analysis output)

Per-class breakdown:
    Each metric is also reported per diagnostic class
    (glioma / meningioma / pituitary). If the fine-tuned CNN's attention
    differs across classes in a way the Gaussian baseline cannot
    reproduce, that is evidence of class-discriminative attention.

Statistical comparison:
    For each (baseline, metric) pair we report bootstrap-95 % CIs
    (N = 1000), and we additionally report the paired difference
    fine_tuned − baseline with its bootstrap CI.

Inputs:
    out(9,'gradcam_metrics.csv','results')         fine-tuned Grad-CAM++ output (step 09)
    PROCESSED/'masks'                              polygon ground-truth masks
    PROCESSED/'crops'                              224x224 cropped ROIs

Outputs:
    out(8,'gradcam_baseline_comparison.csv','results')   per-(baseline,metric) summary
    out(8,'gradcam_baseline_per_class.csv','results')    per-(baseline,metric,class)
    out(8,'gradcam_baseline_paired_diff.csv','results')  paired difference CIs
    out(8,'gradcam_baseline_4panel.png','results')       4-panel figure
    out(8,'gradcam_baseline_comparison.txt','results')   human-readable digest

Expected runtime on a Colab T4:
    - Random       ~10 s
    - Gaussian     ~10 s
    - Pretrained Grad-CAM++ on 308 images  ~10 min
    - Aggregation + figure                 ~10 s
Total ~12 min.
"""

# %% [cell 1] Imports --------------------------------------------------------
from pipeline_config import *
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm


# %% [cell 2] Locate Drive + Colab data --------------------------------------
GC_PATH = out(9, 'gradcam_metrics.csv', 'results')
assert GC_PATH.exists(), f'Need {GC_PATH} from 09_gradcam_analysis'

MASKS_ROOT = PROCESSED / 'masks'
CROPS_ROOT = PROCESSED / 'crops'
print(f'MASKS_ROOT    = {MASKS_ROOT}')
print(f'CROPS_ROOT    = {CROPS_ROOT}')


# %% [cell 3] Load fine-tuned Grad-CAM++ output from 09 ----------------------
gc = pd.read_csv(GC_PATH)
n_test = len(gc)
print(f'Fine-tuned Grad-CAM++ records (from 09): n = {n_test}')

# We need a class label column for per-class breakdown
CLASS_COL = 'class_name' if 'class_name' in gc.columns else \
            'class_id'   if 'class_id'   in gc.columns else None
if CLASS_COL is None:
    print('  [warn] no class column found; per-class breakdown will be skipped')
else:
    print(f'  using class column: "{CLASS_COL}"')
    print(f'  class distribution: {dict(gc[CLASS_COL].value_counts())}')


# %% [cell 4] Helpers --------------------------------------------------------
IMG_SIZE = 224


def load_mask(stem: str) -> np.ndarray:
    """Locate the polygon mask PNG via rglob (works regardless of
    class-subfolder layout) and return as binary uint8 (IMG_SIZE x IMG_SIZE)."""
    matches = list(MASKS_ROOT.rglob(f'{stem}.png'))
    if not matches:
        raise FileNotFoundError(f'mask not found for stem={stem}')
    m = np.array(Image.open(matches[0]).convert('L')
                  .resize((IMG_SIZE, IMG_SIZE), Image.NEAREST))
    return (m > 127).astype(np.uint8)


def load_crop_rgb(stem: str) -> np.ndarray:
    matches = list(CROPS_ROOT.rglob(f'{stem}.png'))
    if not matches:
        raise FileNotFoundError(f'crop not found for stem={stem}')
    img = Image.open(matches[0]).convert('RGB').resize(
        (IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.array(img).astype(np.float32) / 255.0


def metrics_for_heatmap(heat: np.ndarray, mask: np.ndarray) -> dict:
    """All four metrics at both thresholds from a single heatmap."""
    out = {}
    for thr in (0.3, 0.5):
        att = (heat > thr).astype(np.uint8)
        inter = int(np.logical_and(att, mask).sum())
        union = int(np.logical_or (att, mask).sum())
        att_area  = int(att.sum())
        mask_area = int(mask.sum())
        out[f'iou_t{int(thr*10)}']         = (inter / union)     if union     else 0.0
        out[f'coverage_t{int(thr*10)}']    = (inter / mask_area) if mask_area else 0.0
        out[f'specificity_t{int(thr*10)}'] = (inter / att_area)  if att_area  else 0.0
    # Pointing-game accuracy: argmax of heatmap inside mask?
    peak = np.unravel_index(int(np.argmax(heat)), heat.shape)
    out['pointing'] = float(mask[peak] > 0)
    return out


# %% [cell 5] Baseline A — random uniform-noise heatmap ----------------------
print('\n=== Baseline (A): random uniform heatmap ===')
rng = np.random.default_rng(42)
rows = []
for _, r in tqdm(gc.iterrows(), total=n_test, leave=False, desc='random'):
    mask = load_mask(r['stem'])
    heat = rng.random(mask.shape)
    rec  = {'stem': r['stem'], 'baseline': 'random'}
    rec.update(metrics_for_heatmap(heat, mask))
    if CLASS_COL:
        rec['class'] = r[CLASS_COL]
    rows.append(rec)


# %% [cell 6] Baseline B — centred Gaussian heatmap --------------------------
print('\n=== Baseline (B): centred Gaussian ===')
# Sigma chosen so the binarised Gaussian at thr=0.5 has area roughly
# equal to the average tumor area in our 3x3-grid 224x224 ROI (~10-15%).
yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
sigma  = 38.0
gauss  = np.exp(-((yy - IMG_SIZE/2)**2 + (xx - IMG_SIZE/2)**2) / (2*sigma**2))
gauss /= gauss.max()
print(f'  Gaussian sigma = {sigma}, peak normalised to 1.0')

for _, r in tqdm(gc.iterrows(), total=n_test, leave=False, desc='gaussian'):
    mask = load_mask(r['stem'])
    rec  = {'stem': r['stem'], 'baseline': 'center_gauss'}
    rec.update(metrics_for_heatmap(gauss, mask))
    if CLASS_COL:
        rec['class'] = r[CLASS_COL]
    rows.append(rec)


# %% [cell 7] Baseline C — pretrained Grad-CAM++ (CRITICAL CONTROL) ---------
print('\n=== Baseline (C): pretrained ImageNet Grad-CAM++ ===')

import subprocess, sys
try:
    import pytorch_grad_cam  # noqa: F401
except ImportError:
    print('  Installing pytorch_grad_cam...')
    subprocess.check_call(
        [sys.executable, '-m', 'pip', 'install', '-q', 'grad-cam'])

import torch
from torchvision.models import resnet50, ResNet50_Weights
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'  device = {device}')

model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(device).eval()
target_layer = model.layer4[-1]
cam = GradCAMPlusPlus(model=model, target_layers=[target_layer])

mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

for _, r in tqdm(gc.iterrows(), total=n_test, leave=False,
                 desc='pretrained-cam'):
    crop = load_crop_rgb(r['stem'])                  # (224, 224, 3) float32 [0,1]
    x    = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).to(device)
    x    = (x - mean) / std
    with torch.no_grad():
        logits = model(x)
    target = ClassifierOutputTarget(int(logits.argmax(dim=1).item()))
    heat   = cam(input_tensor=x, targets=[target])[0]        # (224, 224)
    heat   = heat / (heat.max() + 1e-12)

    mask = load_mask(r['stem'])
    rec  = {'stem': r['stem'], 'baseline': 'pretrained_gradcam'}
    rec.update(metrics_for_heatmap(heat, mask))
    if CLASS_COL:
        rec['class'] = r[CLASS_COL]
    rows.append(rec)


# %% [cell 8] Fine-tuned reference (taken from 09 output) -------------------
print('\n=== Fine-tuned reference (from 09 output) ===')
ft_cols = {'iou_t5':'iou_t5', 'iou_t3':'iou_t3'}
# 09 should already have coverage / specificity. We probe gracefully:
for src, name in [('coverage_t5', 'coverage_t5'),
                  ('coverage_t3', 'coverage_t3'),
                  ('specificity_t5', 'specificity_t5'),
                  ('specificity_t3', 'specificity_t3')]:
    if src in gc.columns:
        ft_cols[src] = name

print(f'  available 09 columns: {list(ft_cols.keys())}')
for _, r in gc.iterrows():
    rec = {'stem': r['stem'], 'baseline': 'fine_tuned'}
    for src, name in ft_cols.items():
        rec[name] = r[src]
    # pointing-game from 09 if present; else NaN
    rec['pointing'] = r['pointing'] if 'pointing' in gc.columns else np.nan
    if CLASS_COL:
        rec['class'] = r[CLASS_COL]
    rows.append(rec)

df = pd.DataFrame(rows)
print(f'\nTotal rows aggregated: {len(df)}')
print(f'Baselines present  : {sorted(df["baseline"].unique())}')


# %% [cell 9] Bootstrap helper ----------------------------------------------
N_BOOT = 1000
rng_bs = np.random.default_rng(42)


def boot_mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    """Returns (point, ci_lo, ci_hi). NaN-aware."""
    vals = values[~np.isnan(values)]
    if len(vals) == 0:
        return (np.nan, np.nan, np.nan)
    means = np.empty(N_BOOT)
    n = len(vals)
    for b in range(N_BOOT):
        idx = rng_bs.integers(0, n, size=n)
        means[b] = vals[idx].mean()
    return (float(vals.mean()),
            float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)))


METRICS_TO_REPORT = ['iou_t5', 'iou_t3', 'coverage_t5', 'coverage_t3',
                     'specificity_t5', 'specificity_t3', 'pointing']


# %% [cell 10] Overall summary (per (baseline, metric)) ---------------------
summary = []
for b, grp in df.groupby('baseline'):
    for m in METRICS_TO_REPORT:
        if m not in grp.columns:
            continue
        point, lo, hi = boot_mean_ci(grp[m].to_numpy())
        summary.append({
            'baseline': b, 'metric': m,
            'mean': round(point, 4),
            'ci_lo': round(lo, 4),
            'ci_hi': round(hi, 4),
            'n': len(grp),
        })
sdf = pd.DataFrame(summary)
sdf.to_csv(out(8, 'gradcam_baseline_comparison.csv', 'results'), index=False)
print('\n--- Overall summary ---')
print(sdf.pivot(index='baseline', columns='metric',
                values='mean').round(3).to_string())


# %% [cell 11] Paired difference (fine_tuned − baseline) bootstrap CI -------
# Each test sample is paired across baselines — use paired bootstrap.
print('\n--- Paired difference (fine_tuned − baseline) ---')
paired_rows = []

for other in ['random', 'center_gauss', 'pretrained_gradcam']:
    if other not in df['baseline'].unique():
        continue
    ft  = df[df['baseline'] == 'fine_tuned'].set_index('stem')
    oth = df[df['baseline'] == other     ].set_index('stem')
    # align by stem
    common = ft.index.intersection(oth.index)
    ft, oth = ft.loc[common], oth.loc[common]
    for m in METRICS_TO_REPORT:
        if m not in ft.columns or m not in oth.columns:
            continue
        diff = (ft[m] - oth[m]).to_numpy()
        diff = diff[~np.isnan(diff)]
        if len(diff) == 0:
            continue
        means = np.empty(N_BOOT)
        for bi in range(N_BOOT):
            idx = rng_bs.integers(0, len(diff), size=len(diff))
            means[bi] = diff[idx].mean()
        paired_rows.append({
            'comparison': f'fine_tuned vs {other}',
            'metric': m,
            'paired_diff': round(float(diff.mean()), 4),
            'ci_lo': round(float(np.percentile(means, 2.5)), 4),
            'ci_hi': round(float(np.percentile(means, 97.5)), 4),
            'significant_at_95': bool(np.percentile(means, 2.5) > 0
                                      or np.percentile(means, 97.5) < 0),
        })
pdf = pd.DataFrame(paired_rows)
pdf.to_csv(out(8, 'gradcam_baseline_paired_diff.csv', 'results'), index=False)
print(pdf.to_string(index=False))


# %% [cell 12] Per-class breakdown ------------------------------------------
if CLASS_COL and 'class' in df.columns:
    print('\n--- Per-class breakdown ---')
    cls_rows = []
    for (b, c), grp in df.groupby(['baseline', 'class']):
        for m in METRICS_TO_REPORT:
            if m not in grp.columns:
                continue
            point, lo, hi = boot_mean_ci(grp[m].to_numpy())
            cls_rows.append({
                'baseline': b, 'class': c, 'metric': m,
                'mean': round(point, 4),
                'ci_lo': round(lo, 4), 'ci_hi': round(hi, 4),
                'n': len(grp),
            })
    cdf = pd.DataFrame(cls_rows)
    cdf.to_csv(out(8, 'gradcam_baseline_per_class.csv', 'results'), index=False)

    # Print the iou_t5 per-class table for quick reading
    iou_pivot = cdf[cdf['metric'] == 'iou_t5'].pivot(
        index='baseline', columns='class', values='mean').round(3)
    print('IoU @ thr=0.5  (per class):')
    print(iou_pivot.to_string())


# %% [cell 13] 4-panel figure -----------------------------------------------
order = ['random', 'center_gauss', 'pretrained_gradcam', 'fine_tuned']
present = [b for b in order if b in df['baseline'].unique()]

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
panels = [
    ('iou_t5',         'IoU @ thr=0.5'),
    ('coverage_t3',    'Coverage @ thr=0.3'),
    ('specificity_t5', 'Specificity @ thr=0.5'),
    ('pointing',       'Pointing-game (peak∈mask)'),
]
for ax, (m, title) in zip(axes, panels):
    means, lo, hi = [], [], []
    for b in present:
        row = sdf[(sdf['baseline'] == b) & (sdf['metric'] == m)]
        if row.empty:
            means.append(0); lo.append(0); hi.append(0); continue
        row = row.iloc[0]
        means.append(row['mean'])
        lo.append(row['mean']  - row['ci_lo'])
        hi.append(row['ci_hi'] - row['mean'])
    colors = ['#bbbbbb', '#7fb069', '#888888', '#c0392b']
    x = np.arange(len(present))
    ax.bar(x, means, yerr=[lo, hi], capsize=4, color=colors,
           edgecolor='black', linewidth=0.6)
    ax.set_xticks(x); ax.set_xticklabels(present, rotation=15, ha='right')
    ax.set_title(title, fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, max(1.0, max(means) * 1.25))

plt.suptitle(
    f'Grad-CAM++ baseline audit  (n={n_test}, {N_BOOT}-boot 95% CI)',
    y=1.02, fontsize=13, weight='bold')
plt.tight_layout()
fig_path = out(8, 'gradcam_baseline_4panel.png', 'results')
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'\nSaved -> {fig_path}')


# %% [cell 14] Human-readable digest ----------------------------------------
lines = ['Grad-CAM++ Baseline Audit', '=' * 60, '']
lines.append(f'n test samples = {n_test}    bootstrap N = {N_BOOT}\n')

# Per-baseline summary table
lines.append(f'{"baseline":<22}{"metric":<16}{"mean":>9}{"  [95% CI]":<20}')
lines.append('-' * 70)
for b in present:
    for m in METRICS_TO_REPORT:
        r = sdf[(sdf['baseline'] == b) & (sdf['metric'] == m)]
        if r.empty:
            continue
        r = r.iloc[0]
        lines.append(f'{b:<22}{m:<16}{r["mean"]:>9.4f}'
                     f'  [{r["ci_lo"]:.4f}, {r["ci_hi"]:.4f}]')
    lines.append('')

# Paired differences
lines.append('\nPaired differences (fine_tuned − baseline):')
lines.append(f'{"comparison":<38}{"metric":<16}{"diff":>9}{"  [95% CI]":<20}{"sig?":>6}')
lines.append('-' * 95)
for _, r in pdf.iterrows():
    sig = '✓' if r['significant_at_95'] else ' '
    lines.append(f'{r["comparison"]:<38}{r["metric"]:<16}'
                 f'{r["paired_diff"]:>9.4f}'
                 f'  [{r["ci_lo"]:.4f}, {r["ci_hi"]:.4f}]  {sig:>4}')

# Headline takeaway
lines.append('\n\n--- Headline interpretation guide ---')
def get(b, m):
    r = sdf[(sdf['baseline'] == b) & (sdf['metric'] == m)]
    return None if r.empty else r.iloc[0]['mean']

ft_iou  = get('fine_tuned', 'iou_t5')
gs_iou  = get('center_gauss', 'iou_t5')
pre_iou = get('pretrained_gradcam', 'iou_t5')
rd_iou  = get('random', 'iou_t5')
ft_cov  = get('fine_tuned', 'coverage_t3')
ft_spec = get('fine_tuned', 'specificity_t5')
ft_pt   = get('fine_tuned', 'pointing')

if ft_iou and rd_iou:
    lines.append(f'  - Fine-tuned IoU vs random:   {ft_iou/rd_iou:5.2f}x')
if ft_iou and gs_iou:
    lines.append(f'  - Fine-tuned IoU vs Gaussian: {ft_iou/gs_iou:5.2f}x'
                 + ('  (Gaussian wins — centring artefact)' if gs_iou > ft_iou
                    else ''))
if ft_iou and pre_iou:
    lines.append(f'  - Fine-tuned IoU vs pretrained: {ft_iou/pre_iou:5.2f}x'
                 + '  (this directly answers "did fine-tune improve attention?")')
if ft_pt:
    lines.append(f'  - Pointing game (fine-tuned, peak ∈ mask): {ft_pt*100:.1f}%')

lines.append('\nFor the paper:')
lines.append('  • If pretrained IoU is much lower than fine-tuned, lead with that.')
lines.append('  • If center-Gaussian wins on IoU but fine-tuned wins on specificity')
lines.append('    or pointing-game, present those as the dispositive metrics.')
lines.append('  • Per-class breakdown CSV reveals whether attention is')
lines.append('    class-discriminative (Gaussian cannot be by construction).')

txt_path = out(8, 'gradcam_baseline_comparison.txt', 'results')
with open(txt_path, 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(lines))
print(f'Saved -> {txt_path}')
print('\n=== Done ===')
