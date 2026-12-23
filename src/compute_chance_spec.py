# -*- coding: utf-8 -*-
"""Chance-level specificity = expected fraction of attention inside the tumor if
attention were placed uniformly at random over the crop = mean(mask_area/crop_area).
Reads the step-01 split.csv (has mask_area, crop_h, crop_w)."""
from pipeline_config import *
import pandas as pd

p = out(1, 'split.csv', 'processed')
df = pd.read_csv(p)
df['frac'] = df['mask_area'] / (df['crop_h'] * df['crop_w'])
print(f'n = {len(df)}')
print(f'mean tumor-area fraction of crop (chance specificity): {df["frac"].mean():.4f}')
print(f'median: {df["frac"].median():.4f}')
print(f'by class:\n{df.groupby("class_name")["frac"].mean().round(4).to_string()}')
print(f'\n=> observed Grad-CAM specificity 0.610 is {0.610/df["frac"].mean():.1f}x chance')
