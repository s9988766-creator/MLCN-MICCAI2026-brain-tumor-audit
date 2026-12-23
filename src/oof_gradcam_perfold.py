# -*- coding: utf-8 -*-
"""Aggregate OOF Grad-CAM metrics: per-fold mean +/- std, per-class, and
correct-vs-misclassified (failure-case). Reads results/oof_gradcam_metrics.csv."""
from pipeline_config import *
import numpy as np
import pandas as pd

M = pd.read_csv(RESULTS / 'oof_gradcam_metrics.csv')
print(f'n = {len(M)}')


def perfold(col):
    pf = M.groupby('fold')[col].mean()
    return pf.mean(), pf.std()


print('\n=== per-fold mean +/- std (tau=0.5) ===')
for col in ['iou', 'coverage', 'specificity']:
    m, s = perfold(col)
    print(f'  {col:<12} {m:.4f} +/- {s:.4f}')
print('  --- tau=0.3 ---')
for col in ['iou_t3', 'coverage_t3', 'specificity_t3']:
    m, s = perfold(col)
    print(f'  {col:<12} {m:.4f} +/- {s:.4f}')

print(f'\nfrac IoU>=0.5 : {(M["iou"] >= 0.5).mean():.4f}')

print('\n=== per-class (mean) ===')
print(M.groupby('class_name')[['iou', 'coverage', 'specificity']].mean().round(4).to_string())

print('\n=== correct vs misclassified (failure-case) ===')
g = M.groupby('correct')[['iou', 'coverage', 'specificity']].mean().round(4)
n = M.groupby('correct').size()
print(g.to_string())
print('counts:', n.to_dict())
# per-fold IoU for correct vs incorrect (mean+/-std over folds)
for c in (1, 0):
    sub = M[M['correct'] == c]
    pf = sub.groupby('fold')['iou'].mean()
    label = 'correct' if c == 1 else 'misclassified'
    print(f'  {label}: IoU {pf.mean():.4f} +/- {pf.std():.4f}  (n={len(sub)})')
