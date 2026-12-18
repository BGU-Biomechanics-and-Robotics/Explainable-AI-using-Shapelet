"""Panels (c) and (d) of Figs 5-8 for the four shapelets analysed in detail.

(c) angle series of one training swimmer (PANEL_C_SWIMMER) with that swimmer's closest subsequence to the shapelet in red
(d) closest subsequence of every training swimmer (green: competitive, red: developing) and the learned shapelet (blue)

Panels (a) and (b) of these figures are video frames and are not produced by this code.
Reads the models saved by 1_shapelets_and_classifiers/01_learn_shapelets.ipynb.
Writes outputs/figures/Fig{5..8}{c,d}_<feature>.png and .tif.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from swimlib.analysis import Context
from swimlib.config import DETAIL_SHAPELETS, FIGURES_DIR, PANEL_C_SWIMMER
from swimlib.plotting import set_style, save_figure, GREEN, RED, BLUE, TICK, LABEL, LEGEND

set_style()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
PANEL_C_SIZE, PANEL_D_SIZE = (7.0, 1.7), (3.3, 2.8)     # inches
NOT_DRAWN_IN_PANEL_D = {'elbow': ['S43'], 'wrist': ['S43']}   # series with a gap inside the stroke cycle

ctx = Context()


def style_axes(ax):
    ax.tick_params(labelsize=TICK)
    ax.set_xlabel('Timestamp', fontsize=LABEL)
    ax.set_ylabel('Angle (deg)', fontsize=LABEL)


for fig_name, feature in DETAIL_SHAPELETS.items():
    angle = {'shoulder_second': 'shoulder', 'forearm': 'forearm', 'elbow': 'elbow', 'wrist': 'wrist'}[feature]
    shapelet, starts = ctx.shapelet(feature)
    length = len(shapelet)
    X_train = ctx.train_matrix(angle)

    # (c)
    best = ctx.train_ids.index(PANEL_C_SWIMMER)
    series = X_train[best].ravel()
    fig, ax = plt.subplots(figsize=PANEL_C_SIZE)
    ax.plot(series, color='#1f77b4', linewidth=1.3)
    ax.plot(range(starts[best], starts[best] + length), series[starts[best]:starts[best] + length],
            color='red', linewidth=2.2, label='Closest Subsequence')
    ax.set_xlim(0, len(series))
    ax.legend(fontsize=LEGEND, loc='upper right')
    style_axes(ax)
    fig.tight_layout(pad=0.4)
    save_figure(fig, FIGURES_DIR / f'{fig_name}c_{feature}', tiff_dpi=600)
    plt.close(fig)

    # (d)
    fig, ax = plt.subplots(figsize=PANEL_D_SIZE)
    for i, (swimmer, label) in enumerate(zip(ctx.train_ids, ctx.y_train)):
        if swimmer in NOT_DRAWN_IN_PANEL_D.get(feature, []):
            continue
        ax.plot(X_train[i].ravel()[starts[i]:starts[i] + length], color=GREEN if label == 1 else RED, linewidth=0.8)
    ax.plot(shapelet, color=BLUE, linewidth=2.6)
    ax.legend(handles=[Line2D([0], [0], color=GREEN, label='Competitive'), Line2D([0], [0], color=RED, label='Developing'),
                       Line2D([0], [0], color=BLUE, linewidth=2.6, label='Learned Shapelet')], fontsize=LEGEND, loc='best')
    ax.set_xlim(0, length - 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    style_axes(ax)
    fig.tight_layout(pad=0.4)
    save_figure(fig, FIGURES_DIR / f'{fig_name}d_{feature}', tiff_dpi=600)
    plt.close(fig)
    print(f'{fig_name} ({feature}): shapelet length {length}, panel (c) swimmer {PANEL_C_SWIMMER}, '
          f'match {starts[best]}-{starts[best] + length - 1}')
