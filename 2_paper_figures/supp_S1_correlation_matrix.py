"""S1: Spearman correlation between the shapelet distances of the 12 selected shapelets (all 49 swimmers).

The distance of a swimmer to a shapelet is the distance of the closest subsequence of the swimmer's angle series.
The correlation therefore says whether two shapelets rank the swimmers in the same way, not whether their shapes are alike.
Writes outputs/tables/S1_correlation_matrix.xlsx and outputs/figures/S1_Fig_correlation_matrix.png/.tif.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swimlib.analysis import Context
from swimlib.config import FEATURES, FEATURE_LABELS, TABLES_DIR, FIGURES_DIR
from swimlib.plotting import set_style, save_figure

set_style()
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

ctx = Context()
dist = pd.DataFrame({FEATURE_LABELS[f]: ctx.distances_all(f) for f in FEATURES}, index=ctx.swimmers)
corr = dist.corr(method='spearman')
corr.to_excel(TABLES_DIR / 'S1_correlation_matrix.xlsx')

labels, n, M = list(corr.columns), len(corr), corr.values
fig, ax = plt.subplots(figsize=(6.8, 5.9))
im = ax.imshow(M, cmap='RdBu_r', vmin=-1, vmax=1)
for i in range(n):
    for j in range(n):
        ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7.5, color='white' if abs(M[i, j]) > 0.6 else 'black')
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(labels, rotation=45, ha='right', rotation_mode='anchor', fontsize=9)
ax.set_yticklabels(labels, fontsize=9)
ax.set_xticks(np.arange(-.5, n, 1), minor=True)
ax.set_yticks(np.arange(-.5, n, 1), minor=True)
ax.grid(which='minor', color='white', linewidth=0.8)
ax.tick_params(which='minor', length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label('Spearman correlation of shapelet distance', fontsize=9)
cb.ax.tick_params(labelsize=8)
fig.tight_layout(pad=0.4)
save_figure(fig, FIGURES_DIR / 'S1_Fig_correlation_matrix', bbox_inches='tight', pad_inches=0.08)
print(corr.round(2).to_string())
