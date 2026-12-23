"""
04_extract_radiomics.py
========================
Extract handcrafted, medically interpretable Radiomics features using
scikit-image. Replaces PyRadiomics because the latter's setup.py is broken on
Python 3.12 (Colab's default runtime).

Feature categories (the ones explicitly named in the proposal):
  firstorder   intensity statistics (mean, std, skew, kurtosis, entropy, ...)
  shape2D      2D shape (area, perimeter, sphericity, solidity, eccentricity)
  glcm         GLCM textures (contrast, energy, correlation, ASM, ...) at d=1,3

Inputs:
  SPLIT_PATIENT                            patient-disjoint split (col split_new)
  PROCESSED/'crops'/{class}/*.png
  PROCESSED/'masks'/{class}/*.png   (binary, foreground = tumor)

Outputs:
  out(4,'radiomics_raw.csv','features')    label cols + ~32 feature cols

Run order on Colab: cells 1 -> 8. Expected runtime ~5 min on Colab CPU.
"""

# %% [cell 1] Imports --------------------------------------------------------
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from scipy.stats import skew, kurtosis
from skimage.measure import regionprops, shannon_entropy
from skimage.feature import graycomatrix, graycoprops


# %% [cell 2] Paths ----------------------------------------------------------
from pipeline_config import *
print('SPLIT_PATIENT:', SPLIT_PATIENT, '| exists:', SPLIT_PATIENT.exists())


# %% [cell 3] Feature-computation helpers ------------------------------------
def firstorder_features(image: np.ndarray, mask: np.ndarray) -> dict | None:
    """16 first-order intensity statistics computed within the mask."""
    pixels = image[mask > 0].astype(np.float64)
    if len(pixels) < 5:
        return None
    centered = pixels - pixels.mean()
    return {
        'firstorder_Mean':            float(pixels.mean()),
        'firstorder_StdDev':          float(pixels.std()),
        'firstorder_Variance':        float(pixels.var()),
        'firstorder_Min':             float(pixels.min()),
        'firstorder_Max':             float(pixels.max()),
        'firstorder_Range':           float(pixels.max() - pixels.min()),
        'firstorder_10Percentile':    float(np.percentile(pixels, 10)),
        'firstorder_25Percentile':    float(np.percentile(pixels, 25)),
        'firstorder_Median':          float(np.percentile(pixels, 50)),
        'firstorder_75Percentile':    float(np.percentile(pixels, 75)),
        'firstorder_90Percentile':    float(np.percentile(pixels, 90)),
        'firstorder_Skewness':        float(skew(pixels)) if pixels.std() > 0 else 0.0,
        'firstorder_Kurtosis':        float(kurtosis(pixels)) if pixels.std() > 0 else 0.0,
        'firstorder_Energy':          float(np.sum(pixels ** 2)),
        'firstorder_Entropy':         float(shannon_entropy(pixels.astype(np.uint8))),
        'firstorder_MeanAbsDev':      float(np.mean(np.abs(centered))),
    }


def shape2d_features(mask: np.ndarray) -> dict | None:
    """10 shape features derived from skimage.measure.regionprops on the mask."""
    mask_int = mask.astype(int)
    props = regionprops(mask_int)
    if not props:
        return None
    p = max(props, key=lambda x: x.area)        # in case of stray components
    area  = float(p.area)
    perim = float(max(p.perimeter, 1.0))
    minor = float(max(p.minor_axis_length, 1.0))
    return {
        'shape2D_Area':               area,
        'shape2D_Perimeter':          perim,
        'shape2D_Eccentricity':       float(p.eccentricity),
        'shape2D_Solidity':           float(p.solidity),
        'shape2D_Extent':             float(p.extent),
        'shape2D_EquivalentDiameter': float(p.equivalent_diameter),
        'shape2D_MajorAxisLength':    float(p.major_axis_length),
        'shape2D_MinorAxisLength':    float(p.minor_axis_length),
        'shape2D_Elongation':         float(p.major_axis_length / minor),
        'shape2D_Sphericity':         float(4 * np.pi * area / (perim ** 2)),
    }


def glcm_features(image: np.ndarray, mask: np.ndarray) -> dict | None:
    """GLCM textures computed on the mask's bbox region.

    Quantises intensity to 32 levels, averages over 4 angles (0, 45, 90, 135
    deg), reports each property separately for distances d=1 and d=3.
    Produces 6 props x 2 distances = 12 features.
    """
    ys, xs = np.where(mask > 0)
    if len(ys) < 25:
        return None
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    img_bbox = image[y0:y1, x0:x1]
    if img_bbox.size == 0 or min(img_bbox.shape) < 4:
        return None

    img_q = (img_bbox.astype(np.float64) / 255.0 * 31.0).clip(0, 31).astype(np.uint8)
    distances = [1, 3]
    angles    = [0.0, np.pi/4, np.pi/2, 3*np.pi/4]
    try:
        glcm = graycomatrix(img_q, distances=distances, angles=angles,
                            levels=32, symmetric=True, normed=True)
    except Exception:
        return None

    feats = {}
    for prop in ('contrast', 'dissimilarity', 'homogeneity',
                 'energy', 'correlation', 'ASM'):
        vals = graycoprops(glcm, prop)             # shape (n_distances, n_angles)
        for i, d in enumerate(distances):
            feats[f'glcm_{prop}_d{d}'] = float(vals[i].mean())
    return feats


def extract_all(image: np.ndarray, mask: np.ndarray) -> dict | None:
    """Combine all feature categories. Returns None if any sub-extractor fails."""
    fo = firstorder_features(image, mask)
    sh = shape2d_features(mask)
    gl = glcm_features(image, mask)
    if fo is None or sh is None or gl is None:
        return None
    out = {}
    out.update(fo); out.update(sh); out.update(gl)
    return out


# %% [cell 4] Load split.csv -------------------------------------------------
df = pd.read_csv(SPLIT_PATIENT)
# use the patient-disjoint split column produced by the resplit step
df['split'] = df['split_new']
df['crop_path'] = df.apply(
    lambda r: str(PROCESSED / 'crops' / r['class_name'] / f"{r['stem']}.png"),
    axis=1,
)
df['mask_path'] = df.apply(
    lambda r: str(PROCESSED / 'masks' / r['class_name'] / f"{r['stem']}.png"),
    axis=1,
)
print(f'Samples to process: {len(df)}')
print(df['class_name'].value_counts())


# %% [cell 5] Quick test on a single sample ----------------------------------
sample = df.iloc[0]
img  = np.array(Image.open(sample['crop_path']).convert('L'))
mask = np.array(Image.open(sample['mask_path']).convert('L')) > 127
feats = extract_all(img, mask)
print(f'Extracted {len(feats)} features for test sample.')
print('First 10:')
for k, v in list(feats.items())[:10]:
    print(f'  {k:32s} = {v:.4f}')


# %% [cell 6] Run full extraction (~5 min) -----------------------------------
all_records = []
failed = []
for _, row in tqdm(df.iterrows(), total=len(df), desc='radiomics'):
    try:
        img  = np.array(Image.open(row['crop_path']).convert('L'))
        mask = np.array(Image.open(row['mask_path']).convert('L')) > 127
        feats = extract_all(img, mask)
        if feats is None:
            failed.append((row['stem'], 'extractor returned None'))
            continue
        feats['stem']       = row['stem']
        feats['class_id']   = int(row['class_id'])
        feats['class_name'] = row['class_name']
        feats['split']      = row['split']
        all_records.append(feats)
    except Exception as e:
        failed.append((row['stem'], str(e)[:80]))

print(f'\nSuccessful: {len(all_records)} / {len(df)}')
print(f'Failed:     {len(failed)}')
if failed:
    print('First few failures:')
    for stem, err in failed[:5]:
        print(f'  {stem}: {err}')


# %% [cell 7] Build DataFrame and save ---------------------------------------
radiomics_df = pd.DataFrame(all_records)
label_cols   = ['stem', 'class_id', 'class_name', 'split']
feature_cols = [c for c in radiomics_df.columns if c not in label_cols]
radiomics_df = radiomics_df[label_cols + feature_cols]

out_csv = out(4, 'radiomics_raw.csv', 'features')
radiomics_df.to_csv(out_csv, index=False)
print(f'Saved {radiomics_df.shape} -> {out_csv}')


# %% [cell 8] Sanity check + feature-class summary --------------------------
print(f'Shape:          {radiomics_df.shape}')
print(f'Feature count:  {len(feature_cols)}')
print(f'\nClass distribution:')
print(radiomics_df['class_name'].value_counts())

# Group features by category (firstorder / shape2D / glcm)
by_class = defaultdict(list)
for f in feature_cols:
    by_class[f.split('_')[0]].append(f)
print('\nFeature counts by category:')
for cls in sorted(by_class):
    print(f'  {cls:12s}: {len(by_class[cls]):3d}')

# NaN / Inf check
nan_count = int(radiomics_df[feature_cols].isna().sum().sum())
inf_count = int(np.isinf(radiomics_df[feature_cols].to_numpy()).sum())
print(f'\nNaN values: {nan_count}')
print(f'Inf values: {inf_count}')

# Medical sanity test: meningioma should be more circular (higher sphericity)
# and more solid than glioma (which is often irregular).
print('\nMedical sanity check (Sphericity by class):')
print(radiomics_df.groupby('class_name')['shape2D_Sphericity']
                 .describe()[['mean', 'std']].round(3))
print('\nMedical sanity check (Solidity by class):')
print(radiomics_df.groupby('class_name')['shape2D_Solidity']
                 .describe()[['mean', 'std']].round(3))
print('\nGLCM contrast by class (higher = more heterogeneous = often glioma):')
print(radiomics_df.groupby('class_name')['glcm_contrast_d1']
                 .describe()[['mean', 'std']].round(3))
