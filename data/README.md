# Data

The imaging data is **not redistributed here** — it belongs to its original
authors and carries their license. This directory holds only the two small
tables that pin down *how* the data was split, which is the part that has to
travel with the code for the results to be reproducible.

| File | Size | In git | What it is |
|---|---|---|---|
| `split_by_patient.csv` | 387 KB | yes | patient-disjoint split assignment for all 3,064 slices |
| `cvind.mat` | 5.6 KB | yes | official Cheng et al. patient-wise 5-fold index |
| `raw/` | 1.8 GB | **no** | where you put the downloaded dataset |

---

## Getting the dataset

The pipeline reads the **Roboflow/Kaggle YOLOv8 repackaging** of the Cheng et al.
dataset, because that version ships the polygon segmentation labels the
preprocessing step needs.

```bash
# Kaggle CLI (needs ~/.kaggle/kaggle.json)
kaggle datasets download -d pkdarabi/medical-image-dataset-brain-tumor-detection
unzip -q medical-image-dataset-brain-tumor-detection.zip -d data/raw
```

Place it so that the following exists:

```
data/raw/BrainTumorYolov8/
├── data.yaml
├── train/{images,labels}/
├── valid/{images,labels}/
└── test/{images,labels}/
```

…or put it anywhere and set `MLCN_RAW_DATASET` to that path instead. Labels are
YOLO-segmentation lines (`class x1 y1 x2 y2 ... xn yn`, normalized); the
preprocessing step also accepts 4-value bounding boxes as a fallback.

Class ids follow `data.yaml` order: `0 = glioma, 1 = meningioma, 2 = pituitary`.

### Original source

The underlying data is Cheng et al. (2015), 3,064 T1-weighted contrast-enhanced
slices from **233 patients**, with expert-delineated tumor borders:

- Dataset: <https://figshare.com/articles/dataset/brain_tumor_dataset/1512427>
- Official 5-fold index `cvind.mat`: <https://ndownloader.figshare.com/files/7005344>
  (the pipeline downloads this automatically if `data/cvind.mat` is absent)

```bibtex
@article{cheng2015enhanced,
  title   = {Enhanced Performance of Brain Tumor Classification via Tumor Region
             Augmentation and Partition},
  author  = {Cheng, Jun and Huang, Wei and Cao, Shuangliang and Yang, Ru and
             Yang, Wei and Yun, Zhaoqiang and Wang, Zhijian and Feng, Qianjin},
  journal = {PLOS ONE},
  volume  = {10}, number = {10}, pages = {e0140381}, year = {2015}
}
```

Cite this paper in any derived work. The Kaggle/Roboflow repackaging is a
redistribution of it, not an independent dataset.

---

## Class distribution

| Class | Slices |
|---|---|
| glioma | 1,426 |
| meningioma | 706 |
| pituitary | 930 |
| **total used** | **3,062** |

3,064 slices exist; 2 are dropped by preprocessing (ROI smaller than 16 px or
mask area under 25 px). The meningioma class is the minority at 23 %, which is
handled during training with a `WeightedRandomSampler` rather than by resampling
the data on disk.

---

## `split_by_patient.csv`

The patient-disjoint split. This file is the reason the reported accuracy is
honest, and it is version-controlled so it travels with the code.

| Column | Meaning |
|---|---|
| `filename` | original Roboflow filename |
| `stem` | filename without extension — the join key used everywhere downstream |
| `prefix` | original Cheng slice index (1–3064); joins to `cvind.mat` |
| `pid` | recovered patient id |
| `class_name`, `class_id` | diagnosis |
| `split_old` | the original Roboflow folder split — **leaky**, slices from one patient appear in several splits |
| `split_new` | the corrected patient-disjoint split |

Only `split_new` should be used. `split_old` is retained so that
`src/01b_data_leakage_check.py` can document the original problem.

The patient ids were recovered because Roboflow does not publish them: the
`prefix` is the original Cheng slice index, and the Cheng `.mat` files carry a
`PID` field, so joining on the index restores the patient grouping. The
5-fold pipeline then maps `prefix` through `cvind.mat` to get each slice's
official fold.

### `cvind.mat`

A single vector of length 3,064 giving each slice's fold (1–5), as published by
Cheng et al. Using the *official* folds rather than a fresh random split is what
makes the accuracy comparable to prior work on this dataset. The file is HDF5-
format MATLAB, read with `h5py`.

---

## Preprocessing: the 3×3 grid crop

`src/01_preprocess.py` does not crop to the tumor boundary. It takes the polygon
bounding box and expands it by `MARGIN = 2.0` on each side, so the region of
interest spans **3× the tumor bbox** in both width and height, placing the tumor
in the **center cell of a 3×3 grid**.

This was deliberate. Cropping tightly to the tumor boundary classified worse in
our earlier runs. Tumor *location* and the appearance of surrounding tissue are
themselves diagnostic — meningiomas are extra-axial and sit against the dura,
pituitary tumors are at the sella, gliomas are intra-axial — so discarding the
peritumoral context throws away class-discriminative signal. The 3×3 framing
keeps that context available to the CNN.

The trade-off is disclosed in the paper: because the tumor is centered by
construction, a center-Gaussian attention baseline scores a *higher* IoU (0.536)
than the model's Grad-CAM (0.315). That geometric prior is why the spatial
analysis reports specificity, per-class breakdowns and paired differences rather
than resting on IoU alone.

Masks are the dataset's polygon ground truth, rasterized with
`PIL.ImageDraw.polygon` — not an Otsu threshold estimate.

Outputs land under `$MLCN_PROJECT/processed/`:

```
processed/
├── crops/{glioma,meningioma,pituitary}/<stem>.png
├── masks/{glioma,meningioma,pituitary}/<stem>.png
└── 01_split.csv
```
