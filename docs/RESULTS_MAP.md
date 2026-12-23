# Which file backs which number

`results/tables/` contains **two generations of analysis**. Mixing them is the
single easiest way to misreport this work, so this document maps every paper
number to its source file and marks the superseded ones. The authoritative
source for any published claim is the
[paper](https://papers.miccai.org/miccai-2026-sat/paper/MLCN_2026_035.pdf).

The rule: **files named `oof_*` or `02_5fold_*` are the paper's.** They are
computed out-of-fold over all 3,062 slices using the official patient-wise
5-fold split. Bare-numbered files (`05_*`, `06_*`, `08_*`, `09_*`, `10_*`, `12_*`)
come from an earlier single fixed split with n = 993 (valid + test) and are kept
only for provenance.

---

## Authoritative: paper numbers

| Paper claim | Value | Source file | How it is derived |
|---|---|---|---|
| Classification accuracy | 96.46 ± 1.39 % | `02_5fold_summary.txt` | mean ± std of the 5 per-fold TTA accuracies |
| OOF accuracy | 96.37 % | `02_5fold_summary.txt` | all 3,062 out-of-fold predictions pooled |
| Macro F1 | 0.9580 | `02_5fold_summary.txt` | classification report over pooled OOF |
| Per-class F1 | glioma 0.9775 / meningioma 0.9271 / pituitary 0.9695 | `02_5fold_summary.txt` | — |
| Meningioma recall | 0.9008 | `02_5fold_summary.txt` | the paper's main error mode |
| Per-slice predictions | 3,062 rows | `02_5fold_oof_predictions.csv` | `stem, class_id, class_name, fold, pred` |
| Patient-level majority vote | 98.28 % (4 / 233 patients wrong) | derived from `02_5fold_oof_predictions.csv` | aggregate predictions per patient, take the mode |
| Clustering ARI, fine-tuned | **0.904** | `oof_perfold_interpretability.csv` → `ari_ft` | mean over the 5 folds |
| Clustering ARI, pretrained | 0.260 | `oof_perfold_interpretability.csv` → `ari_pre` | mean over the 5 folds |
| Clustering ARI, radiomics | 0.256 | `oof_perfold_interpretability.csv` → `ari_rad` | mean over the 5 folds |
| Strongly-aligned dims ρ₀.₅, fine-tuned | **24.5 %** | `oof_perfold_interpretability.csv` → `frac_ft` | mean over the 5 folds |
| Strongly-aligned dims ρ₀.₅, pretrained | 5.6 % | `oof_perfold_interpretability.csv` → `frac_pre` | mean over the 5 folds |
| Median per-dim max \|r\| | 0.40 fine-tuned / 0.22 pretrained | `oof_perfold_interpretability.csv` → `med_ft`, `med_pre` | mean over the 5 folds |
| Alignment by radiomic family | intensity 19.5 % / texture 6.3 % / shape 3.1 % | `oof_category_breakdown.csv` | `frac_gt0.5_mean`, `model == finetuned` |
| Grad-CAM specificity | **0.608** | `oof_gradcam_summary.csv` | support-weighted mean of `specificity_mean` over the 3 classes |
| Grad-CAM per class | glioma 0.409 / meningioma 0.851 / pituitary 0.728 | `oof_gradcam_summary.csv` | — |
| Grad-CAM IoU per class | glioma 0.252 / meningioma 0.309 / pituitary 0.373 | `oof_gradcam_summary.csv` | — |
| Radiomics + classical ML baselines | logistic 86.47 %, SVM-linear 86.39 %, SVM-RBF 86.29 %, RF 83.81 %, KNN-15 82.33 %, KNN-5 80.07 % | `radiomics_5fold_baselines.csv` | 5-fold mean ± std on the 19 selected features |

### Reproducing the headline aggregates

`oof_perfold_interpretability.csv` has one row per fold; the paper reports the
plain mean across the 5 rows. To verify:

```python
import pandas as pd
d = pd.read_csv('results/tables/oof_perfold_interpretability.csv')
print(d[['ari_ft', 'ari_pre', 'ari_rad', 'frac_ft', 'frac_pre', 'med_ft', 'med_pre']].mean())
# ari_ft 0.9041  ari_pre 0.2602  ari_rad 0.2555
# frac_ft 0.2447  frac_pre 0.0557  med_ft 0.4009  med_pre 0.2436
```

Grad-CAM specificity is weighted by class support, not a plain mean:

```python
g = pd.read_csv('results/tables/oof_gradcam_summary.csv')
print((g.specificity_mean * g.n).sum() / g.n.sum())   # 0.6076
```

### Supporting OOF tables

Large per-slice tables behind the spatial analyses. Not quoted directly in the
paper but needed to regenerate its figures.

| File | Rows | Contents |
|---|---|---|
| `oof_gradcam_metrics.csv` | 3,062 | per-slice IoU / coverage / specificity |
| `oof_gradcam_spatial.csv` | 3,062 | attention centroid and spread per slice |
| `oof_spatial_byclass.csv` | 3,062 | spatial statistics split by diagnosis |
| `oof_gradcam_centerbaseline.csv` | 3,062 | center-Gaussian control baseline |
| `oof_offcenter_test.csv` | 3,062 | off-center crop robustness check |
| `oof_layerC_controls.csv` | 3,062 | alternative-layer Grad-CAM controls |
| `oof_perclass_alignment.csv` | 3 | alignment computed within each diagnosis |

---

## Superseded: earlier single-split run (n = 993)

Kept for provenance. **Do not cite these.** They come from one fixed
train/valid/test split, and the accuracy they chain back to is the leaky 99.03 %.
That early version of the project is documented in
[`archive/`](../archive/README.md), which states the same thing from the
narrative side.

| File | What it says | Superseded by |
|---|---|---|
| `06_clustering_metrics.csv` | ARI 0.869 fine-tuned, n = 993 | `oof_perfold_interpretability.csv` (0.904) |
| `08_radiomic_category_breakdown.csv` / `.txt` | per-family alignment, n = 993 | `oof_category_breakdown.csv` |
| `09_gradcam_metrics.csv`, `09_gradcam_metrics_v2.csv`, `09_gradcam_summary.csv` | Grad-CAM on 320 test slices | `oof_gradcam_metrics.csv`, `oof_gradcam_summary.csv` |
| `05_supervised_baseline_results.csv` / `_summary.txt` | radiomic baselines on a 2742/320 split; also states "approx 98.7 %" for the CNN | `radiomics_5fold_baselines.csv` |
| `10_bootstrap_ci_summary.csv` / `.txt` | bootstrap CIs around the single-split accuracy | the paper reports fold mean ± std, not a bootstrap CI |
| `02_confusion_matrix.png`, `02_training_curves.png` | single-split training artifacts | `02_5fold_confusion.png` |
| `07_umap_outliers.csv` | outlier analysis on the single split | not in the camera-ready |
| `08_best_cnn_per_radiomic.csv` | best-matching CNN dim per radiomic feature, n = 993 | descriptive only |
| `08_gradcam_baseline_*.csv` / `.txt` | center-Gaussian comparison on the single split | `oof_gradcam_centerbaseline.csv` |
| `12_permutation_test_alignment.csv` / `.txt` | 500-permutation global null, n = 993 | see the caveat below |
| `02_aug_ablation_correlation.txt`, `02_singlesplit_improved_summary.txt` | intermediate ablations | not in the camera-ready |

### Two files that need a specific warning

**`12_permutation_test_alignment.*`** — this analysis ran and returned p = 0.002
for every test (the floor of 500 permutations), with fine-tuned ρ₀.₅ = 49.6 % vs.
a null of 0.00 %. It is **not in the camera-ready**, for a reason that matters: the
null shuffles radiomic row order *globally*, which destroys class structure and
CNN–radiomic correspondence at the same time. It therefore shows only that
alignment is non-random — it cannot distinguish genuine semantic correspondence
from both representations merely encoding the diagnosis label, which is precisely
the confound the reviewers raised. `src/12c_within_class_permutation.py` permutes
only within a diagnosis, preserving class structure, and is the correct form of
this test. It has not been run on the OOF sample.

**`oof_correlation_summary.csv`** — reports `frac_gt_0.5` as 0.018 for fine-tuned
vs. 0.049 for pretrained, i.e. the *opposite* ordering from the paper's 24.5 % vs.
5.6 %. This file pools all folds into one correlation computation rather than
computing per fold and averaging. The paper uses the per-fold figures in
`oof_perfold_interpretability.csv`. Treat `oof_correlation_summary.csv` as a
diagnostic artifact, not a result.

---

## Figures

`results/figures/` holds 19 PNGs. The ones used in the paper:

| Figure | File |
|---|---|
| 5-fold OOF confusion matrix | `02_5fold_confusion.png` |
| Concept alignment by radiomic family | `concept_alignment.png`, `concept_alignment_3panel.png` |
| Per-class alignment | `perclass_alignment.png` |
| Grad-CAM qualitative examples (OOF) | `oof_gradcam_examples.png` |
| Grad-CAM metric distributions (OOF) | `oof_gradcam_distribution.png` |
| Off-center crop robustness | `offcenter_perclass.png`, `oof_offcenter_examples.png` |

The remainder (`06_clustering_metrics.png`, `07_dim_reduction_scatter.png`,
`07_umap_outliers_figure.png`, `08_*.png`, `09_gradcam_*.png`,
`12_permutation_test_alignment.png`, `02_confusion_matrix.png`,
`02_training_curves.png`) belong to the superseded single-split run.

Note that `src/gen_alignment_fig.py` draws `concept_alignment.png` from values
**hard-coded in the script**, transcribed from the paper table, rather than
reading `oof_perfold_interpretability.csv`. If those values are ever revised,
edit the arrays at the top of that script too.
