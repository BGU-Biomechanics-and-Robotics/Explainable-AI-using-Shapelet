"""Fig 4: feature importance of the 12 shapelets in the three classifiers (representative partition).

Reads outputs/tables/feature_importance_per_partition.xlsx (written by 1_shapelets_and_classifiers/02_classifiers.ipynb).
Writes outputs/figures/Fig4.png and Fig4.tif (one column wide, 3.5 in).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swimlib.config import TABLES_DIR, FIGURES_DIR, FIG4_PARTITION, FEATURE_LABELS
from swimlib.plotting import set_style, save_figure

set_style()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
COLORS = {'Random Forest': '#0072B2', 'XGBoost': '#E69F00', 'Decision Tree': '#009E73'}   # colour-blind safe

imp = pd.read_excel(TABLES_DIR / 'feature_importance_per_partition.xlsx', index_col=[0, 1])
d = imp.loc[FIG4_PARTITION].rename(columns=FEATURE_LABELS)           # rows: classifiers, columns: shapelets
order = d.mean().sort_values(ascending=True).index                   # ascending, so the most important is on top

fig, ax = plt.subplots(figsize=(3.5, 4.2))
h = 0.26
y = np.arange(len(order))
for clf, offset in zip(d.index, [h, 0, -h]):
    ax.barh(y + offset, d.loc[clf, order].values, height=h * 0.92, color=COLORS[clf], label=clf)
ax.set_yticks(y)
ax.set_yticklabels(order, fontsize=8)
ax.tick_params(axis='x', labelsize=8)
ax.set_xlabel('Feature importance', fontsize=9)
ax.legend(fontsize=8, frameon=False, loc='lower right')
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
ax.set_ylim(-0.6, len(order) - 0.4)
fig.tight_layout(pad=0.4)
save_figure(fig, FIGURES_DIR / 'Fig4', tiff_dpi=600)
print(d.round(3).T.loc[order[::-1]])
