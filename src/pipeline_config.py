# -*- coding: utf-8 -*-
"""
pipeline_config.py  —  shared config for ALL pipeline steps.

Every step does `from pipeline_config import *` and then:
  - reads the raw dataset from RAW_DATASET
  - reads/writes intermediate + final artifacts under ONE project folder
  - names outputs with `out(step, name, kind)` so every saved file is prefixed
    with its producing step number, e.g. out(6, 'clustering_metrics.csv')
    -> <PROJECT>/results/06_clustering_metrics.csv

PATHS ARE NOT HARD-CODED. Three environment variables control everything:

  MLCN_RAW_DATASET   directory holding the Roboflow BrainTumorYolov8 export
                     (must contain train/ valid/ test/ with images+labels)
  MLCN_PROJECT       directory for all generated artifacts
                     (processed/ features/ models/ results/)
  MLCN_CVIND         path to the official Cheng 5-fold index cvind.mat
                     (optional; defaults to the copy shipped in data/)

Resolution order for each:
  1. the environment variable, if set
  2. Google Colab defaults, if running in Colab
  3. a repo-relative default (see below)

Repo-relative defaults let you clone and run with zero configuration once the
dataset is in place:
  RAW_DATASET -> <repo>/data/raw/BrainTumorYolov8
  PROJECT     -> <repo>/_work
Both are gitignored. See data/README.md for how to obtain the dataset.

Check what the current machine resolves to:
    python src/pipeline_config.py
"""
import os
from pathlib import Path

# <repo>/src/pipeline_config.py -> <repo>
REPO = Path(__file__).resolve().parent.parent


def _env_path(name):
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else None


def _in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        return False


# --- RAW_DATASET / PROJECT --------------------------------------------------
RAW_DATASET = _env_path('MLCN_RAW_DATASET')
PROJECT = _env_path('MLCN_PROJECT')

if (RAW_DATASET is None or PROJECT is None) and _in_colab():
    from google.colab import drive
    if not Path('/content/drive/MyDrive').exists():
        drive.mount('/content/drive')
    _YM = Path('/content/drive/MyDrive/Colab Notebooks/[YM] ML Colab')
    RAW_DATASET = RAW_DATASET or _YM / '四' / 'BrainTumorYolov8'
    PROJECT = PROJECT or _YM / 'brain_tumor_pipeline'

RAW_DATASET = RAW_DATASET or REPO / 'data' / 'raw' / 'BrainTumorYolov8'
PROJECT = PROJECT or REPO / '_work'

# --- artifacts that travel WITH the code (version-controlled, small) ---------
# Patient-disjoint split table. This is what makes the accuracy honest: no
# patient's slices straddle train/valid/test. Produced by resplit_by_patient.py.
SPLIT_PATIENT = REPO / 'data' / 'split_by_patient.csv'

# Official Cheng et al. patient-wise 5-fold assignment (figshare). The 5-fold
# training steps download it on demand if missing; the repo ships a copy so the
# exact fold assignment used in the paper is pinned.
CVIND = _env_path('MLCN_CVIND') or REPO / 'data' / 'cvind.mat'
CVIND_URL = 'https://ndownloader.figshare.com/files/7005344'


def _d(name):
    p = PROJECT / name
    p.mkdir(parents=True, exist_ok=True)
    return p


PROCESSED = _d('processed')     # crops/, masks/, split tables
FEATURES = _d('features')       # cnn_*.npy, radiomics_*.csv, labels.csv
MODELS = _d('models')           # *.pt checkpoints, training logs
RESULTS = _d('results')         # metrics csv, figures png

_KINDS = {'processed': PROCESSED, 'features': FEATURES,
          'models': MODELS, 'results': RESULTS}


def out(step, name, kind='results'):
    """Output path prefixed with the producing step number (zero-padded).
    out(2, 'resnet50_finetuned.pt', 'models') -> models/02_resnet50_finetuned.pt"""
    return _KINDS[kind] / f'{int(step):02d}_{name}'


def ensure_cvind():
    """Return CVIND, downloading the official 5-fold index if it is missing."""
    if not CVIND.exists():
        import urllib.request
        CVIND.parent.mkdir(parents=True, exist_ok=True)
        print(f'cvind.mat not found, downloading from {CVIND_URL} ...')
        urllib.request.urlretrieve(CVIND_URL, CVIND)
    return CVIND


def describe():
    """Print resolved paths and flag anything missing. Run this first."""
    rows = [('REPO', REPO, True),
            ('RAW_DATASET', RAW_DATASET, RAW_DATASET.exists()),
            ('PROJECT', PROJECT, PROJECT.exists()),
            ('SPLIT_PATIENT', SPLIT_PATIENT, SPLIT_PATIENT.exists()),
            ('CVIND', CVIND, CVIND.exists())]
    for k, v, ok in rows:
        print(f'{"OK" if ok else "MISSING":<7}  {k:14s}: {v}')
    for k, v in _KINDS.items():
        print(f'{"":<7}  {k:14s}: {v}')
    if not RAW_DATASET.exists():
        print('\nRAW_DATASET is missing. Set MLCN_RAW_DATASET or place the '
              'dataset at the path above. See data/README.md.')


if __name__ == '__main__':
    describe()
