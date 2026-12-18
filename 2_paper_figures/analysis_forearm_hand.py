"""Forearm and hand angle over the underwater stroke (all 49 swimmers), as quoted in the Results and Discussion.

Time is expressed as percent of the interval from hand entry (0%) to the start of recovery (100%, where the hand series
becomes zero). Reports, by level (Welch t-test, uncorrected):
  - the time at which the forearm angle first reaches 90 degrees (perpendicular to the swimming direction)
  - the share of the interval in which the forearm is within 70-110 degrees
  - the hand's mean absolute deviation from 90 degrees in each 10% segment of the interval
  - hand exit (timestamp at which each keypoint's series becomes zero)
Writes outputs/tables/forearm_hand_by_level.xlsx.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from swimlib.analysis import Context, recovery_start
from swimlib.config import TABLES_DIR

ctx = Context()
TABLES_DIR.mkdir(parents=True, exist_ok=True)
t_rec = recovery_start(ctx, 'hand').values
y = ctx.y
forearm = pd.read_csv(Path(__file__).resolve().parents[1] / 'data' / 'angles' / 'forearm.csv', index_col=0).values.astype(float)
hand = pd.read_csv(Path(__file__).resolve().parents[1] / 'data' / 'angles' / 'hand.csv', index_col=0).values.astype(float)
pct = np.arange(0, 101)


def on_pct_grid(M):
    """Each swimmer's series resampled onto 0..100% of the hand-entry-to-recovery-start interval."""
    out = np.full((len(M), len(pct)), np.nan)
    for i, row in enumerate(M):
        x = np.arange(int(t_rec[i]))
        out[i] = np.interp(pct, x / t_rec[i] * 100, row[:int(t_rec[i])])
    return out


F, H = on_pct_grid(forearm), on_pct_grid(hand)
rows = []


def compare(name, values):
    a, b = values[y == 1], values[y == 0]
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    rows.append({'Measure': name, 'Competitive mean': a.mean(), 'Competitive SD': a.std(ddof=1), 'n comp': len(a),
                 'Developing mean': b.mean(), 'Developing SD': b.std(ddof=1), 'n dev': len(b),
                 'Welch p': stats.ttest_ind(a, b, equal_var=False).pvalue})


cross = np.array([pct[np.argmax(row >= 90)] if (row >= 90).any() else np.nan for row in F])
compare('Forearm first reaches 90 deg (% of interval)', cross)
compare('Share of interval with forearm in 70-110 deg (%)', ((F >= 70) & (F <= 110)).mean(axis=1) * 100)
for lo in range(0, 100, 10):
    seg = np.abs(H[:, lo:lo + 11] - 90).mean(axis=1)
    compare(f'Hand |angle - 90| at {lo}-{lo + 10}% of interval (deg)', seg)
for angle in ('hand', 'forearm', 'elbow', 'wrist'):
    raw = pd.read_csv(Path(__file__).resolve().parents[1] / 'data' / 'angles' / f'{angle}.csv', index_col=0)
    compare(f'{angle.capitalize()} exit (timestamp)', recovery_start(ctx, angle).values.astype(float))

out = pd.DataFrame(rows)
out.round(4).to_excel(TABLES_DIR / 'forearm_hand_by_level.xlsx', index=False)
pd.set_option('display.width', 220)
print(out.round(3).to_string(index=False))
