<div align="center">

# Do CNNs Learn Clinically Meaningful Imaging Representations?<br>A Portable Multi-level Representation Audit for Brain Tumor MRI Classification

**Bo-Wei Lai**<sup>1</sup>, **Li-Fen Chen**<sup>2,3,\*</sup>

<sup>1</sup> Department of Biomedical Engineering, National Yang Ming Chiao Tung University, Taipei, Taiwan<br>
<sup>2</sup> Institute of Brain Science, National Yang Ming Chiao Tung University, Taipei, Taiwan<br>
<sup>3</sup> Center for Advanced Radiology and Neuroimaging, National Yang Ming Chiao Tung University, Hsinchu, Taiwan<br>
<sup>\*</sup> Corresponding author

*MICCAI 2026 Workshop on Machine Learning in Clinical Neuroimaging (MLCN)*

[![Paper](https://img.shields.io/badge/Paper-Open%20Access-b31b1b.svg)](https://papers.miccai.org/miccai-2026-sat/paper/MLCN_2026_035.pdf)
[![Venue](https://img.shields.io/badge/Workshop-MLCN%20@%20MICCAI-1f6feb.svg)](https://mlcnworkshop.github.io)
[![Data](https://img.shields.io/badge/Data-Cheng%20%2F%20Figshare-6f42c1.svg)](https://doi.org/10.1371/journal.pone.0140381)
[![Tutorial](https://img.shields.io/badge/%E4%B8%AD%E6%96%87%E5%B0%8E%E8%AE%80-%E4%BA%92%E5%8B%95%E7%89%88-d2602a.svg)](https://s9988766-creator.github.io/tutorials/mlcn2026/)

<img src="docs/fig1_shifted_input.png" width="680" alt="Grad-CAM follows tumors re-cropped to the image corner">

<sub><b>Figure 1.</b> Shifted-input control. Tumors were re-cropped to the upper-left corner (top, red outlines).
Grad-CAM for the predicted class moves with the tumor rather than staying at the image center (bottom).</sub>

</div>

---

## TL;DR

Brain tumor MRI classifiers already exceed 95% accuracy, so we ask a different question: **what has the network actually learned?** We audit a fine-tuned ResNet-50 at three levels (representation geometry, alignment with radiomic descriptors, and spatial attention) using out-of-fold embeddings from patient-level cross-validation, with no retraining.

| Level | Finding | Number |
|---|---|---|
| Classification | ResNet-50 vs. best radiomics classifier (patient-level 5-fold) | **96.46 ± 1.39%** vs 86.47 ± 1.21% |
| I · Geometry | Embeddings cluster by diagnosis after fine-tuning | ARI **0.904** (pretrained 0.260, radiomics 0.256) |
| II · Radiomic alignment | Share of dimensions with \|ρ\| > 0.5 to a radiomic descriptor | **5.6% → 24.5%** (about 4×); intensity dominates |
| III · Spatial attention | Share of attention on the tumor (τ = 0.5) | meningioma 0.85, pituitary 0.73, **glioma 0.41** (diffuse) |
| Control | Tumors shifted to an image corner (no retraining) | accuracy 85.6%; attention centroid tracks the tumor (r = 0.61 / 0.68) |

## Abstract

Deep learning models for brain tumor MRI classification reach near-saturated accuracy, yet high performance does not guarantee that learned representations reflect clinically meaningful imaging structure. Most interpretability methods rely on saliency maps or architecture-specific modifications, giving only indirect evidence about the geometry and clinical validity of internal features. We propose a model-agnostic, retraining-free representation audit that shifts interpretability from visualization toward quantitative evaluation of learned feature spaces. By utilizing patient-level out-of-fold (OOF) embeddings from cross-validation, the framework maintains strict separation between training and evaluation. It tests three hypotheses: (1) a diagnostic-structure hypothesis, whether embeddings organize by diagnosis; (2) a radiomic-correspondence hypothesis, whether latent features align with radiomic descriptors; and (3) a spatial-stability hypothesis, whether attribution remains stable under tumor-centered spatial perturbation. Auditing a ResNet-50 on the Cheng/Figshare dataset, the audit shows that supervised learning induces a highly structured space, with radiomic alignment increasing about fourfold over the pretrained baseline and strong diagnostic separability (ARI = 0.90). Because the network is optimized on the same diagnostic labels used for evaluation, this organization is expected in direction and is reported as descriptive rather than as independent evidence of clinical validity. Spatial-stability analysis reveals subtype-dependent behavior: focal tumors (meningioma, pituitary) show stable attention consistent with the annotated tumor region, whereas infiltrative gliomas are diffuse and perturbation-sensitive. Overall, representation-level auditing complements post-hoc explainability and offers a practical and reproducible tool for probing whether high-performing medical CNNs learn representations that align with radiomic descriptors and show attention overlap with annotated tumor regions, yielding converging but indirect evidence rather than proof of clinical trustworthiness.

## Method

**Data.** Cheng/Figshare brain tumor MRI: 3,062 contrast-enhanced T1 axial slices from 233 patients (glioma / meningioma / pituitary), each with a tumor polygon. The Roboflow redistribution drops patient IDs, so each slice was matched back to the original `.mat` file to recover **patient IDs and the official five-fold split** (no patient crosses folds). Tumors are cropped with a 3 × 3 contextual box centered on the lesion.

**Model.** ImageNet-pretrained ResNet-50, fully fine-tuned per fold. Every image is embedded (2,048-D global-average-pooling features) only by the fold model that never saw that patient, which gives out-of-fold embeddings for the audit.

**Three audit modules.**

| Module | Question | Measure |
|---|---|---|
| I · Geometric | Does the space organize by diagnosis? | PCA (95% variance) → k-means (k = 3); ARI, NMI vs. labels |
| II · Semantic | Do dimensions align with radiomic descriptors? | Spearman ρ between each dimension and 19 decorrelated descriptors (intensity / shape / texture) |
| III · Spatial | Does attention sit on the lesion? | Grad-CAM vs. tumor polygon: IoU, coverage, tumor / peritumoral / background shares |

Three controls separate learning from the centered crop: the pretrained network on identical inputs, a centered-disk geometric prior, and **shifted inputs** that move the tumor to a corner without retraining.

## Results

**Attention decomposition by class** (centered crops, out-of-fold, τ = 0.5):

| Class | IoU | Tumor | Peritumoral | Background |
|---|---|---|---|---|
| Glioma | 0.252 | 0.409 | 0.428 | 0.163 |
| Meningioma | 0.309 | **0.851** | 0.144 | 0.005 |
| Pituitary | 0.373 | **0.728** | 0.267 | 0.006 |
| Overall | 0.304 | 0.608 | 0.314 | 0.079 |

Fine-tuned specificity is 3.5× the pretrained network's on identical inputs, and on meningioma it exceeds a centered-disk prior (0.851 vs 0.726). With shifted inputs, meningioma and pituitary keep 73% and 72% of attention on tumor + peritumoral tissue, but glioma keeps only 44%. Full tables are in the [paper](https://papers.miccai.org/miccai-2026-sat/paper/MLCN_2026_035.pdf).

**Evaluation protocol matters.** A random slice-level split inflated accuracy to 99.0% through patient leakage, and a single patient-disjoint split swung by about 5 points between validation and test. All reported numbers therefore use patient-level five-fold cross-validation.

## Limitations

The evidence is indirect. Label supervision partly explains the diagnosis-aligned geometry, radiomic descriptors are limited proxies for clinical concepts, descriptor selection was transductive, and alignment scores have no permutation null. Grad-CAM is associative, not causal. The study uses single-center 2D T1 post-contrast data and one backbone.

## Repository contents

The paper is available open access from the link above.

| Path | Contents |
|---|---|
| [`src/`](src/) | The full pipeline, 43 scripts. Paths are environment-driven; [`src/pipeline_config.py`](src/pipeline_config.py) is the only place they live. |
| [`data/`](data/README.md) | The patient-disjoint split and the official Cheng five-fold index. The imaging data itself is not redistributed — see the directory README for how to obtain it. |
| [`results/`](results/) | Every number and figure in the paper: 35 tables in `tables/`, 19 figures in `figures/`. |
| [`scripts/`](scripts/run_pipeline.py) | `run_pipeline.py`, which runs the audit in dependency order on any machine. |
| [`docs/`](docs/) | Reproduction guide, pipeline graph, result-file map, and the README figure. |
| [`archive/`](archive/README.md) | Documentation of an **early exploratory version** (single slice-level split, 99.03% accuracy). Superseded and not comparable to the paper. |

### Reproducing

```bash
pip install -r requirements.txt
python src/pipeline_config.py        # check resolved paths
python scripts/run_pipeline.py       # run the audit
```

Start with **[docs/REPRODUCE.md](docs/REPRODUCE.md)**, which covers environment
setup, obtaining the data, and the known rough edges. Then:

- **[docs/PIPELINE.md](docs/PIPELINE.md)** — step dependency graph, what each
  script reads and writes, model and training configuration, runtimes.
- **[docs/RESULTS_MAP.md](docs/RESULTS_MAP.md)** — which file in `results/` backs
  which number in the paper, and which files are superseded leftovers from the
  early version. Read this before quoting any number from `results/`.
- **[docs/SETUP_zh.md](docs/SETUP_zh.md)** — 中文版環境建置說明。

Most analyses need no GPU and no dataset download:
[`results/tables/02_5fold_oof_predictions.csv`](results/tables/02_5fold_oof_predictions.csv)
holds all 3,062 out-of-fold predictions, so every accuracy figure reproduces from
this repository alone.

The representation-level audits need the out-of-fold embeddings, which are too
large to version. They are published as **[release assets](https://github.com/s9988766-creator/MLCN-MICCAI2026-brain-tumor-audit/releases/latest)**
instead: a 33.5 MB `oof-features.zip` reproduces audit levels I and II with no
GPU and no dataset, and the five fold checkpoints (90 MB each) cover level III.
Extract either into your `$MLCN_PROJECT` directory — see
[docs/REPRODUCE.md](docs/REPRODUCE.md#skipping-training). Retraining from scratch
is about 4 GPU-hours on a T4.

## Citation

```bibtex
@inproceedings{lai2026cnnaudit,
  title     = {Do {CNNs} Learn Clinically Meaningful Imaging Representations? A Portable Multi-level Representation Audit for Brain Tumor {MRI} Classification},
  author    = {Lai, Bo-Wei and Chen, Li-Fen},
  booktitle = {Machine Learning in Clinical Neuroimaging (MLCN), MICCAI 2026 Workshops},
  year      = {2026}
}
```

## License

Code in `src/` and `scripts/` is released under the [MIT License](LICENSE). Result tables and figures in `results/` are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The brain tumor MRI data is covered by neither and is not redistributed here; it remains under the terms set by [Cheng et al. (2015)](https://doi.org/10.1371/journal.pone.0140381).

## Acknowledgments

This work was partially supported by the National Science and Technology Council under Grants NSTC 113-2740-H-A49-002-RE2 and NSTC 114-2410-H-A49-078.
