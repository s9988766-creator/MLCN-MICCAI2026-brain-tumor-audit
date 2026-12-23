#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_pipeline.py — run the paper pipeline in dependency order, on any machine.

Replaces the old Colab-only `run_all.py`, which used IPython `%run` magics and a
hard-coded Google Drive path. This runs each step as a subprocess with `src/` as
the working directory, so every step's `from pipeline_config import *` resolves
and a crash in one step does not take down the interpreter.

Usage:
    python scripts/run_pipeline.py --list
    python scripts/run_pipeline.py                      # paper pipeline, end to end
    python scripts/run_pipeline.py --from oof_gradcam   # resume at a step
    python scripts/run_pipeline.py --only 06 08         # just these (prefix match)
    python scripts/run_pipeline.py --cpu-only           # skip the GPU steps
    python scripts/run_pipeline.py --dry-run

Paths come from src/pipeline_config.py (env vars MLCN_RAW_DATASET / MLCN_PROJECT).
Check them first with:  python src/pipeline_config.py
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / 'src'

# (module, needs_gpu, what it produces) in dependency order.
# This is the chain that produces the camera-ready numbers. See docs/PIPELINE.md.
PAPER_STEPS = [
    ('01_preprocess',               False, '3x3-grid crops + polygon masks'),
    ('02_train_cnn_5fold',          True,  '5 fold checkpoints + OOF predictions'),
    ('04_extract_radiomics',        False, '~38 raw radiomic descriptors'),
    ('05_feature_selection',        False, '19 selected radiomic features'),
    ('oof_analysis',                True,  'OOF CNN features + clustering metrics'),
    ('oof_perfold',                 False, 'per-fold ARI / alignment  [PAPER TABLE]'),
    ('oof_category_breakdown',      False, 'alignment by radiomic family  [PAPER TABLE]'),
    ('oof_perclass_alignment',      False, 'alignment within each diagnosis'),
    ('radiomics_5fold_baseline',    False, 'SVM / KNN / RF baselines  [PAPER TABLE]'),
    ('oof_gradcam',                 True,  'per-slice Grad-CAM metrics  [PAPER TABLE]'),
    ('oof_gradcam_perfold',         False, 'correct vs misclassified attention'),
    ('oof_gradcam_spatial',         True,  'attention centroid / spread'),
    ('oof_spatial_byclass',         True,  'spatial statistics by diagnosis'),
    ('oof_gradcam_centerbaseline',  True,  'center-Gaussian control baseline'),
    ('oof_offcenter_test',          True,  'off-center crop robustness'),
    ('oof_layerC_controls',         True,  'alternative-layer Grad-CAM controls'),
    ('generate_oof_gradcam_examples', True, 'qualitative Grad-CAM figure'),
    ('gen_alignment_fig',           False, 'concept_alignment.png'),
    ('gen_alignment_heatmap_fig',   False, 'concept_alignment_3panel.png'),
    ('gen_offcenter_perclass_fig',  True,  'offcenter_perclass.png'),
]

# Not part of the paper chain. Listed so they are discoverable, never auto-run.
# See docs/PIPELINE.md and docs/RESULTS.md for why each is excluded.
EXTRA_STEPS = [
    ('00_inspect_dataset',          'dataset sanity check — CONTAINS COLAB MAGICS, will not run as a plain script'),
    ('01b_data_leakage_check',      'documents the ORIGINAL leaky split on purpose'),
    ('02_train_cnn',                'superseded single-split ResNet50 training'),
    ('02b_train_cnn_densenet',      'DenseNet121 cross-architecture check'),
    ('02c_train_cnn_singlesplit_improved', 'single-split ablation'),
    ('03_extract_cnn_features',     'single-split feature extraction'),
    ('03b_extract_features_densenet', 'DenseNet feature extraction'),
    ('03c_oof_features',            'writes OOF features under the step-03 names, for the legacy 06/08 steps'),
    ('05b_supervised_baselines',    'superseded single-split radiomic baselines'),
    ('06_clustering',               'superseded single-split clustering'),
    ('07_dim_reduction_viz',        'UMAP / t-SNE scatter'),
    ('07b_outlier_analysis',        'outlier analysis'),
    ('08_correlation_analysis',     'superseded single-split correlation'),
    ('08b_radiomic_category_breakdown', 'superseded single-split family breakdown'),
    ('08c_gradcam_baselines',       'superseded single-split Grad-CAM baselines'),
    ('09_gradcam_analysis',         'superseded single-split Grad-CAM'),
    ('09b_save_gradcam_heatmaps',   'dumps Grad-CAM heatmaps as .npy'),
    ('10_bootstrap_ci',             'bootstrap CIs on the single split'),
    ('12b_permutation_test_alignment', 'GLOBAL permutation null — confounded, see docs/RESULTS.md'),
    ('12c_within_class_permutation', 'within-class permutation null — the correct form, not yet run on OOF'),
    ('oof_aug_ablation',            'augmentation ablation'),
    ('compute_chance_spec',         'chance-level specificity helper'),
]


def show_list():
    print('Paper pipeline (run in this order):\n')
    for i, (mod, gpu, what) in enumerate(PAPER_STEPS, 1):
        print(f'  {i:2d}. {"[GPU]" if gpu else "     "} {mod:<32} {what}')
    print('\nNot in the paper chain (never auto-run; pass explicitly to --only):\n')
    for mod, what in EXTRA_STEPS:
        print(f'      {mod:<38} {what}')
    print('\nResolved paths:')
    subprocess.run([sys.executable, 'pipeline_config.py'], cwd=SRC)


def select(args):
    """Resolve CLI arguments to an ordered, de-duplicated list of steps."""
    if args.only:
        # Every runnable step, paper chain first so --only keeps paper order.
        catalog = PAPER_STEPS + [(m, False, w) for m, w in EXTRA_STEPS]
        wanted = set()
        for pat in args.only:
            hits = [m for m, _, _ in catalog if m.startswith(pat)]
            if not hits:
                sys.exit(f'no step matches {pat!r}; try --list')
            wanted.update(hits)
        steps = [s for s in catalog if s[0] in wanted]
    else:
        steps = PAPER_STEPS
        if args.start:
            names = [m for m, _, _ in steps]
            match = [n for n in names if n.startswith(args.start)]
            if not match:
                sys.exit(f'no step matches {args.start!r}; try --list')
            steps = steps[names.index(match[0]):]

    if args.cpu_only:
        steps = [s for s in steps if not s[1]]
    return steps


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', action='store_true', help='show steps and resolved paths, then exit')
    ap.add_argument('--from', dest='start', metavar='STEP', help='resume from this step (prefix match)')
    ap.add_argument('--only', nargs='+', metavar='STEP', help='run only these steps (prefix match)')
    ap.add_argument('--cpu-only', action='store_true', help='skip steps that need a GPU')
    ap.add_argument('--dry-run', action='store_true', help='print what would run, do not run it')
    ap.add_argument('--keep-going', action='store_true', help='continue after a step fails')
    args = ap.parse_args()

    if args.list:
        show_list()
        return 0

    steps = select(args)
    print(f'{len(steps)} step(s) to run, working directory {SRC}\n')
    failures = []
    for i, (mod, gpu, what) in enumerate(steps, 1):
        tag = '[GPU] ' if gpu else ''
        head = f'[{i}/{len(steps)}] {tag}{mod}  —  {what}'
        print('=' * 78 + f'\n{head}\n' + '=' * 78, flush=True)
        if args.dry_run:
            continue
        t0 = time.time()
        rc = subprocess.run([sys.executable, f'{mod}.py'], cwd=SRC).returncode
        dt = time.time() - t0
        if rc == 0:
            print(f'--- {mod} OK in {dt/60:.1f} min\n', flush=True)
        else:
            print(f'--- {mod} FAILED (exit {rc}) after {dt/60:.1f} min\n', flush=True)
            failures.append(mod)
            if not args.keep_going:
                print('Stopping. Fix it and resume with '
                      f'--from {mod}, or pass --keep-going.')
                return rc

    if failures:
        print(f'Finished with {len(failures)} failure(s): {", ".join(failures)}')
        return 1
    print('All steps completed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
