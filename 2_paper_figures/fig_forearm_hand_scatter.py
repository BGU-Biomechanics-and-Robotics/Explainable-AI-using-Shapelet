"""Hand angle against forearm angle inside each training swimmer's forearm-shapelet window (identity line and linear fit).

Writes outputs/figures/Fig_forearm_hand_scatter.png/.tif (one column, 3.5 in).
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
from swimlib.config import FIGURES_DIR
from swimlib.plotting import set_style, save_figure

set_style()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
GREEN, RED = '#2E8B57', '#D62728'

ctx = Context()
shapelet, start = ctx.shapelet('forearm')
L = len(shapelet)
forearm = ctx.angles['forearm']
hand = ctx.angles['hand']

A, B, G = [], [], []
for q, swimmer in enumerate(ctx.train_ids):
    A += list(forearm.loc[swimmer].values.astype(float)[start[q]:start[q] + L])
    B += list(hand.loc[swimmer].values.astype(float)[start[q]:start[q] + L])
    G += [ctx.y_train[q]] * L
A, B, G = np.array(A), np.array(B), np.array(G)

fig, ax = plt.subplots(figsize=(3.5, 3.5))
lo, hi = min(A.min(), B.min()) - 4, max(A.max(), B.max()) + 4
ax.plot([lo, hi], [lo, hi], color='k', lw=1.1, ls='--', label='Identity (hand = forearm)', zorder=1)
for g, col, name in [(0, RED, 'Developing'), (1, GREEN, 'Competitive')]:
    k = G == g
    ax.scatter(A[k], B[k], s=9, color=col, alpha=.55, edgecolors='none', label=f'{name} (n={int(k.sum() // L)} swimmers)', zorder=2)
slope, intercept = np.polyfit(A, B, 1)
r = np.corrcoef(A, B)[0, 1]
xs = np.array([lo, hi])
ax.plot(xs, slope * xs + intercept, color='#1f4e9c', lw=1.3, label=f'Linear fit: hand = {slope:.2f}·forearm + {intercept:.1f}°', zorder=3)
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_aspect('equal')
ax.set_xlabel('Forearm angle (deg)', fontsize=9)
ax.set_ylabel('Hand angle (deg)', fontsize=9)
ax.tick_params(labelsize=8)
ax.text(.03, .97, f'r = {r:.2f}\nmean |hand − forearm| = {np.mean(np.abs(B - A)):.1f}°\n{len(A)} points, {len(ctx.train_ids)} swimmers',
        transform=ax.transAxes, fontsize=7.2, ha='left', va='top', linespacing=1.3)
ax.legend(fontsize=7, frameon=False, loc='lower right', handlelength=1.8)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
fig.tight_layout(pad=.4)
save_figure(fig, FIGURES_DIR / 'Fig_forearm_hand_scatter', tiff_dpi=600)
print(f'all: r={r:.3f}, slope={slope:.2f}, intercept={intercept:.1f}, mean abs difference={np.mean(np.abs(B - A)):.1f}')
