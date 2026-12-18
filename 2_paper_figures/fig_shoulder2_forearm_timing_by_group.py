"""Shoulder (2nd) and forearm shapelets: where in the stroke cycle each swimmer's closest subsequence lies, by level.

Thin faint lines: each training swimmer's matched window; thick lines: group-mean window drawn at the group's mean start;
medium lines: group mean angle over the cycle. The box gives the start (mean ± SD) and a Welch t-test (uncorrected).
Writes outputs/figures/Fig_shoulder2_forearm_timing_by_group.png/.tif.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from swimlib.analysis import Context
from swimlib.config import FIGURES_DIR, DATA_DIR
from swimlib.plotting import set_style, save_figure

set_style()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
GREEN, RED = '#2E8B57', '#D62728'
PANELS = [('Shoulder (2nd)', 'shoulder_second', 'shoulder', (.03, .04, 'bottom', 'left')),
          ('Forearm', 'forearm', 'forearm', (.03, .97, 'top', 'left'))]

ctx = Context()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharex=True)
t = np.arange(100)
for ax, (name, feature, angle, pos), letter in zip(axes, PANELS, 'ab'):
    shapelet, start = ctx.shapelet(feature)
    L, y = len(shapelet), ctx.y_train
    raw = pd.read_csv(DATA_DIR / 'angles' / f'{angle}.csv', index_col='swimmer_id').loc[ctx.train_ids].values.astype(float)
    raw[raw == 0] = np.nan                                   # missing keypoints are gaps, not zeros
    for g, col in [(0, RED), (1, GREEN)]:
        k = y == g
        mean = np.nanmean(raw[k], axis=0)
        mean[(~np.isnan(raw[k])).sum(axis=0) < k.sum() * 0.5] = np.nan
        ax.plot(t, mean, color=col, lw=1.0, alpha=.55)
        windows = []
        for q in np.where(k)[0]:
            seg = raw[q, start[q]:start[q] + L]
            ax.plot(np.arange(start[q], start[q] + L), seg, color=col, alpha=.22, lw=.8)
            windows.append(seg)
        windows = np.array(windows)
        xs = start[k].mean() + np.arange(L)
        ok = np.sum(~np.isnan(windows), axis=0) >= 0.5 * len(windows)
        ax.plot(xs[ok], np.nanmean(windows, axis=0)[ok], color=col, lw=3.2, solid_capstyle='butt')
    c, d = start[y == 1], start[y == 0]
    p = stats.ttest_ind(c, d, equal_var=False).pvalue
    ax.text(pos[0], pos[1], f'start (mean ± SD):\ncompetitive {c.mean():.1f} ± {c.std(ddof=1):.1f}\n'
            f'developing  {d.mean():.1f} ± {d.std(ddof=1):.1f}\ndiff {c.mean() - d.mean():+.1f} ts, p={p:.3f}',
            transform=ax.transAxes, fontsize=7, va=pos[2], ha=pos[3], linespacing=1.25)
    ax.set_title(f'({letter}) {name} shapelet', fontsize=9, loc='left')
    ax.tick_params(labelsize=8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.set_xlim(20, 92)
    print(f'{name:15s} start competitive {c.mean():.1f} developing {d.mean():.1f} diff {c.mean() - d.mean():+.1f} p={p:.3f}')
for ax in axes:
    ax.set_xlabel('Stroke cycle (timestamp, 0-99)', fontsize=8.5)
axes[0].set_ylabel('Angle (deg)', fontsize=8.5)
handles = [plt.Line2D([], [], color=GREEN, lw=3.2), plt.Line2D([], [], color=RED, lw=3.2),
           plt.Line2D([], [], color='#777', lw=.9, alpha=.7), plt.Line2D([], [], color='#777', lw=.8, alpha=.4)]
fig.legend(handles, ['Competitive: mean match', 'Developing: mean match', 'Group mean angle (thin)', 'Individual swimmers (faint)'],
           loc='lower center', ncol=4, fontsize=7.5, frameon=False, columnspacing=1.2, handlelength=1.6)
fig.tight_layout(rect=(0, .07, 1, 1), pad=.5)
save_figure(fig, FIGURES_DIR / 'Fig_shoulder2_forearm_timing_by_group', tiff_dpi=600)
