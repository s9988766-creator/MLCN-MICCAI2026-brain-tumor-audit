# Pipeline

Every step does `from pipeline_config import *` and writes through
`out(step, name, kind)`, so a file's name states which step produced it:
`out(6, 'clustering_metrics.csv')` → `results/06_clustering_metrics.csv`.
A consumer reads a producer's file by the **producer's** number.

Four output directories, all under `$MLCN_PROJECT` (default `_work/`):

| Directory | Contents |
|---|---|
| `processed/` | `crops/`, `masks/`, `01_split.csv` |
| `features/` | `*.npy` feature arrays, `oof_labels.csv`, radiomic CSVs |
| `models/` | `*.pt` checkpoints, training logs |
| `results/` | every metric table and figure |

Run it with `python scripts/run_pipeline.py` (see `--list`).

---

## The paper chain

```
                          data/split_by_patient.csv ─┐
                          data/cvind.mat ────────────┤
  $MLCN_RAW_DATASET ──► 01_preprocess                │
                            │ processed/crops/, masks/
                            ├──────────────────────► 02_train_cnn_5fold  [GPU]
                            │                           │ models/02_resnet50_fold{1..5}.pt
                            │                           │ results/02_5fold_oof_predictions.csv
                            │                           │ results/02_5fold_summary.txt
                            │                           │
                            └──► 04_extract_radiomics    │
                                   │ features/04_radiomics_raw.csv
                                   ▼                     │
                                 05_feature_selection    │
                                   │ features/05_radiomics_selected.csv
                                   │                     │
                                   └────────┬────────────┘
                                            ▼
                                     oof_analysis  [GPU]
                                       features/oof_cnn_pretrained.npy
                                       features/oof_cnn_finetuned.npy
                                       features/oof_labels.csv
                                       results/oof_clustering_metrics.csv
                                            │
             ┌──────────────┬───────────────┼───────────────┬──────────────────┐
             ▼              ▼               ▼               ▼                  ▼
      oof_perfold   oof_category_   oof_perclass_   radiomics_5fold_      oof_gradcam
                      breakdown       alignment        baseline              [GPU]
   [PAPER TABLE]   [PAPER TABLE]                    [PAPER TABLE]        [PAPER TABLE]
                                                                              │
                              ┌─────────────┬────────────┬──────────┬────────┤
                              ▼             ▼            ▼          ▼        ▼
                   oof_gradcam_perfold  _spatial  _centerbaseline  layerC  generate_
                                      oof_spatial_byclass          controls oof_gradcam_
                                      oof_offcenter_test                    examples
```

### Step by step

| # | Step | GPU | Reads | Writes |
|---|---|---|---|---|
| 1 | `01_preprocess` | | `$MLCN_RAW_DATASET/{train,valid,test}/{images,labels}` | `processed/crops/`, `processed/masks/`, `01_split.csv` |
| 2 | `02_train_cnn_5fold` | ✓ | crops, `split_by_patient.csv`, `cvind.mat` | `models/02_resnet50_fold{1..5}.pt`, `02_5fold_oof_predictions.csv`, `02_5fold_summary.txt`, `02_5fold_confusion.png` |
| 3 | `04_extract_radiomics` | | crops, masks, `split_by_patient.csv` | `features/04_radiomics_raw.csv` (~38 descriptors) |
| 4 | `05_feature_selection` | | `04_radiomics_raw.csv` | `features/05_radiomics_selected.csv` (19 features) |
| 5 | `oof_analysis` | ✓ | fold checkpoints, crops, `05_radiomics_selected.csv` | `features/oof_cnn_{pretrained,finetuned}.npy`, `features/oof_labels.csv`, `oof_clustering_metrics.csv`, `oof_correlation_summary.csv` |
| 6 | `oof_perfold` | | `oof_*` features, `05_radiomics_selected.csv` | `oof_perfold_interpretability.csv` ← **the paper's ARI and ρ₀.₅** |
| 7 | `oof_category_breakdown` | | same | `oof_category_breakdown.csv` |
| 8 | `oof_perclass_alignment` | | same | `oof_perclass_alignment.csv`, `perclass_alignment.png` |
| 9 | `radiomics_5fold_baseline` | | `05_radiomics_selected.csv`, `oof_labels.csv` | `radiomics_5fold_baselines.csv` |
| 10 | `oof_gradcam` | ✓ | fold checkpoints, crops, masks, `oof_labels.csv` | `oof_gradcam_metrics.csv`, `oof_gradcam_summary.csv`, `oof_gradcam_distribution.png` |
| 11 | `oof_gradcam_perfold` | | `oof_gradcam_metrics.csv` | per-fold / failure-case breakdown (stdout) |
| 12 | `oof_gradcam_spatial` | ✓ | checkpoints, crops, masks | `oof_gradcam_spatial.csv` |
| 13 | `oof_spatial_byclass` | ✓ | same | `oof_spatial_byclass.csv` |
| 14 | `oof_gradcam_centerbaseline` | ✓ | same | `oof_gradcam_centerbaseline.csv` |
| 15 | `oof_offcenter_test` | ✓ | same | `oof_offcenter_test.csv`, `oof_offcenter_examples.png` |
| 16 | `oof_layerC_controls` | ✓ | same + `oof_gradcam_metrics.csv` | `oof_layerC_controls.csv` |
| 17 | `generate_oof_gradcam_examples` | ✓ | checkpoints, `oof_gradcam_metrics.csv` | `oof_gradcam_examples.png` |
| 18 | `gen_alignment_fig` | | *values hard-coded in the script* | `concept_alignment.png` |
| 19 | `gen_alignment_heatmap_fig` | | `oof_*` features, `05_radiomics_selected.csv` | `concept_alignment_3panel.png` |
| 20 | `gen_offcenter_perclass_fig` | ✓ | checkpoints, crops, masks | `offcenter_perclass.png` |

`oof_analysis` is the gate: it writes `features/oof_labels.csv` and the two
`oof_cnn_*.npy` arrays that **every** later `oof_*` step reads. If a downstream
step cannot find `oof_labels.csv`, run `oof_analysis` first.

Note that `oof_analysis` extracts its own OOF features rather than reusing
`03c_oof_features.py`. The two produce the same thing under different filenames:
`03c` writes `features/03_cnn_*.npy` so the legacy step-06/08 scripts run
unchanged, while `oof_analysis` writes `features/oof_cnn_*.npy` for the `oof_*`
family. The paper's numbers come from the `oof_*` chain.

---

## Model and training configuration

Recorded here so the setup is citable without reading the source.

| | |
|---|---|
| Backbone | ResNet50, `IMAGENET1K_V2` weights |
| Head | `Sequential(Dropout(0.5), Linear(2048, 3))` |
| Feature layer | 2048-d global average pool |
| Input | 224 × 224 RGB (grayscale replicated), ImageNet normalization |
| Optimizer | AdamW, lr 1e-4, weight decay 1e-4 |
| Schedule | cosine annealing, 18 epochs, batch 16 |
| Loss | cross-entropy, label smoothing 0.1 |
| Class balance | `WeightedRandomSampler`, inverse class frequency |
| Train augmentation | resize 256 → random crop 224, h-flip, rotation ±20°, affine translate 5% / scale 0.9–1.1, color jitter 0.2 |
| Test-time augmentation | mean softmax over original + h-flip + v-flip |
| Seed | 42 (`torch.manual_seed`, `np.random.seed`) |
| Cross-validation | official Cheng patient-wise 5-fold from `cvind.mat` |

The head is `Sequential(Dropout, Linear)` in *every* step that builds the model,
so checkpoints load with `strict=True` throughout. An earlier revision had a
plain `Linear` in some steps and a `Sequential` in others; if you see a
state-dict key mismatch, that is the bug it came from.

A cross-architecture check with DenseNet121 exists (`02b_train_cnn_densenet.py`,
`03b_extract_features_densenet.py`) and reproduced the core findings, but it was
run on the superseded single split and is not part of the paper chain.

---

## Runtime

Measured on a single T4.

| Phase | Time |
|---|---|
| `01_preprocess` | ~3 min, CPU |
| `02_train_cnn_5fold` | ~3–4 h (5 folds × 18 epochs) |
| `04_extract_radiomics` | ~5 min, CPU |
| `oof_analysis` feature extraction | ~15 min |
| Grad-CAM steps (10, 12–17) | ~1–2 h total over 3,062 slices |
| Everything else | minutes |

`02_train_cnn_5fold` needs `num_workers > 0`; the augmentation is heavy enough
that a single-process loader starves the GPU. It is wrapped in
`if __name__ == '__main__'` for this reason, which also makes it safe to launch
on Windows, where worker processes re-import the module.

---

## Steps outside the paper chain

`scripts/run_pipeline.py --list` prints these too. They never run automatically.

**Superseded single-split analyses.** `02_train_cnn`, `03_extract_cnn_features`,
`05b_supervised_baselines`, `06_clustering`, `07_dim_reduction_viz`,
`07b_outlier_analysis`, `08_correlation_analysis`,
`08b_radiomic_category_breakdown`, `08c_gradcam_baselines`,
`09_gradcam_analysis`, `10_bootstrap_ci`. These produced the bare-numbered files
in `results/tables/`; see [RESULTS.md](RESULTS_MAP.md) for what replaced each.

**Documentation of the original problem.** `01b_data_leakage_check` inspects the
*original* leaky folder split on purpose. Running it against the corrected split
would defeat the point.

**Will not run as a plain script.** `00_inspect_dataset` contains Colab shell
magics (`!pip install kaggle`, `!unzip`) in cells `0a`–`0c` for downloading the
dataset inside Colab. Cell 1 onward is plain Python. Either run it in Colab or
skip cells 0a–0c.

**Permutation tests.** `12b_permutation_test_alignment` uses a *global*
permutation null and is confounded; `12c_within_class_permutation` is the
correct within-class form and has not been run on the OOF sample. Neither is in
the camera-ready. [RESULTS.md](RESULTS_MAP.md) explains why this matters.

**Other.** `02c_train_cnn_singlesplit_improved` and `oof_aug_ablation` are
ablations; `09b_save_gradcam_heatmaps` dumps heatmaps as `.npy` (gitignored);
`compute_chance_spec` is a small helper for chance-level specificity.
