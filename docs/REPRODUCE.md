# Reproducing the audit

Practical guide to running the pipeline. For what the audit *is* and what it
found, see the [paper](https://papers.miccai.org/miccai-2026-sat/paper/MLCN_2026_035.pdf)
and the [top-level README](../README.md).

Companion documents:

- [PIPELINE.md](PIPELINE.md) — step dependency graph, what each script consumes
  and produces, model and training configuration, runtimes
- [RESULTS_MAP.md](RESULTS_MAP.md) — which result file backs which paper number,
  and which files are superseded
- [SETUP_zh.md](SETUP_zh.md) — 中文：換機接續與環境重建

---

## What ships in this repository

| | Included | Size |
|---|---|---|
| Pipeline scripts | `src/` — 43 files | 0.3 MB |
| Patient-disjoint split | `data/split_by_patient.csv` | 387 KB |
| Official Cheng 5-fold index | `data/cvind.mat` | 5.6 KB |
| Result tables | `results/tables/` — 35 csv/txt | 3.2 MB |
| Result figures | `results/figures/` — 19 png | 9.2 MB |

**Not included**, by design:

| Excluded | Size | Why |
|---|---|---|
| Raw datasets | 1.8 GB | Licensed by the original authors; see [`data/README.md`](../data/README.md) |
| Fold checkpoints `02_resnet50_fold{1..5}.pt` | 720 MB | Regenerable from `src/02_train_cnn_5fold.py` |
| CNN feature arrays, Grad-CAM heatmaps (`.npy`) | 160 MB | Regenerable from `oof_analysis` / step 09b |

---

## 1. Environment

```bash
git clone https://github.com/s9988766-creator/MLCN-MICCAI2026-brain-tumor-audit.git
cd MLCN-MICCAI2026-brain-tumor-audit
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Install `torch` / `torchvision` from <https://pytorch.org> with the CUDA build
> matching your machine, rather than letting `pip install -r requirements.txt`
> pick one. The pins in `requirements.txt` (torch 2.1.0 + CUDA 12.1) record what
> the results were produced with; they are not portable across GPU setups.
>
> A GPU is required for steps `02*`, `03*`, `09*`, `07b` and the `oof_gradcam*`
> scripts. The remaining steps run on CPU.

## 2. Data

Download the dataset as described in [`data/README.md`](../data/README.md), then
point the pipeline at it:

```bash
export MLCN_RAW_DATASET=/path/to/BrainTumorYolov8   # the YOLOv8 export
export MLCN_PROJECT=/path/to/scratch                # where artifacts get written
```

Both are optional. With neither set, the pipeline reads `data/raw/BrainTumorYolov8`
and writes to `_work/` inside the clone — both gitignored. Verify what your machine
resolves to before running anything:

```bash
python src/pipeline_config.py
```

This prints every resolved path with an `OK` / `MISSING` marker. **No path is
hard-coded anywhere else in the repository** — `src/pipeline_config.py` is the
single place paths live, and every script gets them via
`from pipeline_config import *`.

## 3. Run

```bash
python scripts/run_pipeline.py --list        # ordered steps + resolved paths
python scripts/run_pipeline.py              # the paper pipeline, end to end
python scripts/run_pipeline.py --from oof_gradcam   # resume from a step
python scripts/run_pipeline.py --only 06 08         # run a subset
python scripts/run_pipeline.py --cpu-only           # skip the GPU steps
```

Each script is also directly runnable:

```bash
cd src && python 02_train_cnn_5fold.py
```

Full training is roughly **4–6 GPU-hours** on a single T4 (5 folds × 18 epochs,
plus Grad-CAM extraction over 3,062 slices). Per-step runtimes are in
[PIPELINE.md](PIPELINE.md#runtime).

### Skipping training

Most of the audit reproduces without a GPU, without the dataset, and without
retraining. What you need depends on which level you want to check:

| Audit level | What it measures | What you need |
|---|---|---|
| Classification accuracy | 96.46 ± 1.39 %, macro F1, per-class, patient-level vote | **nothing** — already in this repository |
| I — Representation geometry | clustering ARI 0.904 vs. 0.260 / 0.256 | `oof-features.zip` from the [latest release](https://github.com/s9988766-creator/MLCN-MICCAI2026-brain-tumor-audit/releases/latest) (33.5 MB) |
| II — Radiomic alignment | ρ₀.₅ 5.6 % → 24.5 % | same 33.5 MB download |
| III — Spatial attention | Grad-CAM specificity 0.608 | the five fold checkpoints (90 MB each) **and** the dataset |

`results/tables/02_5fold_oof_predictions.csv` holds all 3,062 out-of-fold
predictions (`stem, class_id, class_name, fold, pred`), which is why the first
row needs nothing: per-class metrics, patient-level majority vote, confusion
structure and bootstrap CIs all derive from it.

Levels I and II need the out-of-fold embeddings, which are too large to version
but are published as release assets. To use them, extract into your
`$MLCN_PROJECT` directory — the path `python src/pipeline_config.py` reports as
`PROJECT`:

```bash
unzip oof-features.zip -d "$MLCN_PROJECT"          # -> $MLCN_PROJECT/features/
python scripts/run_pipeline.py --only oof_perfold oof_category_breakdown \
                                      oof_perclass_alignment radiomics_5fold_baseline
```

Fold checkpoints install the same way, into `$MLCN_PROJECT/models/`. Verify any
download against `SHA256SUMS.txt` in the release. Level III additionally needs
the crops and masks, so it requires the dataset and a run of `01_preprocess`.

---

## Known rough edges

Stated plainly so you do not lose time to them.

- **`src/00_inspect_dataset.py` will not run as `python 00_inspect_dataset.py`.**
  Cells `0a`–`0c` contain Colab shell magics (`!pip install kaggle`, `!unzip`) for
  downloading the dataset inside Colab. Skip them when running locally — the
  script's own docstring says as much, and `scripts/run_pipeline.py` does not
  include step 00 in the paper chain. Everything from cell 1 onward is plain
  Python.
- **Two generations of analysis coexist in `results/tables/`.** Files named
  `oof_*` and `02_5fold_*` are the paper's; bare-numbered files such as
  `06_clustering_metrics.csv` (n = 993) come from the superseded single-split run
  documented in [`archive/`](../archive/README.md). When two files disagree, the
  per-fold OOF one is authoritative. [RESULTS_MAP.md](RESULTS_MAP.md) is the map.
- **Results are not bit-reproducible on GPU.** `SEED = 42` is set for
  `torch.manual_seed` and `np.random.seed`, but cuDNN is left in its default
  nondeterministic mode, so a rerun moves the numbers slightly. Set
  `torch.backends.cudnn.deterministic = True` and
  `torch.backends.cudnn.benchmark = False` if you need exact repeatability, at
  some cost in speed.
- **Radiomic feature selection is transductive.** The 19 descriptors were
  selected once over the whole matrix rather than refit inside each fold. The
  paper discloses this and notes it may give the radiomics baseline a slight
  optimistic bias. Classifier standardization *is* per-fold, and CNN training and
  OOF feature extraction are fully fold-disjoint. Fold-internal refit is future
  work.
- **`src/12b_permutation_test_alignment.py` uses a global permutation null**,
  which breaks class structure and CNN–radiomic correspondence simultaneously,
  so it cannot separate genuine semantic alignment from both sides merely
  encoding the class label. `src/12c_within_class_permutation.py` is the
  within-class replacement. Neither appears in the paper; see
  [RESULTS_MAP.md](RESULTS_MAP.md#two-files-that-need-a-specific-warning).
- **`src/01b_data_leakage_check.py` inspects the original leaky split on
  purpose**, as documentation of the problem. It is not part of the corrected
  pipeline.
- **`src/gen_alignment_fig.py` draws from values hard-coded in the script**,
  transcribed from the paper table, not read from a CSV. If those values are ever
  revised, edit the arrays at the top of that script too.

---

## License

Code in `src/` and `scripts/` is MIT (see [LICENSE](../LICENSE)). Result tables
and figures in `results/` are CC BY 4.0. The datasets are covered by neither and
are not redistributed here — see [`data/README.md`](../data/README.md).
