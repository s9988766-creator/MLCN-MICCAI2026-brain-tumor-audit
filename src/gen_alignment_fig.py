# -*- coding: utf-8 -*-
"""Visualize Table 3: CNN–radiomic concept alignment by family, fine-tuned vs
pretrained (OOF 5-fold). Two panels: rho_0.5 and median |r|."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pipeline_config import RESULTS

fam = ['Intensity', 'Texture', 'Shape', 'Overall']
# rho_0.5 (%) mean and std over folds
pre_rho = np.array([0.4, 0.9, 5.3, 5.6]); pre_rho_sd = np.array([0.4, 1.0, 1.3, 1.7])
ft_rho = np.array([19.5, 6.3, 3.1, 24.5]); ft_rho_sd = np.array([3.7, 7.7, 2.6, 6.5])
# median |r|
pre_med = np.array([0.197, 0.184, 0.197, 0.22])
ft_med = np.array([0.346, 0.309, 0.241, 0.40])

x = np.arange(len(fam)); w = 0.38
PRE, FT = '#bdbdbd', '#2c7fb8'
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.5))

ax[0].bar(x - w/2, pre_rho, w, yerr=pre_rho_sd, capsize=3, label='Pretrained', color=PRE)
ax[0].bar(x + w/2, ft_rho, w, yerr=ft_rho_sd, capsize=3, label='Fine-tuned', color=FT)
ax[0].set_xticks(x); ax[0].set_xticklabels(fam)
ax[0].set_ylabel(r'Strongly-aligned dims  $\rho_{0.5}$  (%)')
ax[0].set_title('(a) Fraction of CNN dims aligned with radiomics')
ax[0].legend(); ax[0].grid(axis='y', alpha=0.3)

ax[1].bar(x - w/2, pre_med, w, label='Pretrained', color=PRE)
ax[1].bar(x + w/2, ft_med, w, label='Fine-tuned', color=FT)
ax[1].set_xticks(x); ax[1].set_xticklabels(fam)
ax[1].set_ylabel(r'Median per-dim max $|r|$')
ax[1].set_title('(b) Typical alignment strength')
ax[1].legend(); ax[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
out = RESULTS / 'concept_alignment.png'
plt.savefig(out, dpi=140, bbox_inches='tight')
print('saved ->', out)
