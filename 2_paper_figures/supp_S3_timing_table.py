"""S3 Table: start and end of each shapelet in the stroke cycle, by proficiency level (39 training swimmers).

Each swimmer's window is the closest subsequence to the shapelet. Two scales:
  raw  - timestamps 0-99 of the time-normalised cycle
  pct  - percent of the interval from hand entry (0%) to the start of recovery (100%), per swimmer; the start of
         recovery is where the hand series becomes zero (hand exits the water)
Windows are cut at the first zero of the shapelet's own angle series (keypoint not visible), so only the visible part is
used; 'n cut at zero' says how many swimmers' windows were cut. Differences are competitive minus developing; Welch
t-test, Mann-Whitney test, Cohen's d, and Holm-adjusted p-values across the 12 shapelets.
Writes outputs/tables/S3_Table_shapelet_timing_by_level.xlsx.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from swimlib.analysis import Context, recovery_start, holm
from swimlib.config import FEATURES, FEATURE_LABELS, SELECTED_SHAPELETS, TABLES_DIR

ctx = Context()
TABLES_DIR.mkdir(parents=True, exist_ok=True)
ids, y = ctx.train_ids, ctx.y_train
t_recovery = recovery_start(ctx, 'hand').loc[ids].values          # 100% reference per swimmer

rows = []
for feature in FEATURES:
    angle, _ = SELECTED_SHAPELETS[feature]
    shapelet, start = ctx.shapelet(feature)
    own_zero = recovery_start(ctx, angle).loc[ids].values         # where this angle's own series becomes zero
    end = start + len(shapelet) - 1
    valid = start < own_zero
    cut = (end >= own_zero) & valid
    end = np.minimum(end, own_zero - 1)
    for scale, (s, e) in {'pct': (start / t_recovery * 100, end / t_recovery * 100),
                          'raw': (start.astype(float), end.astype(float))}.items():
        comp, dev = (y == 1) & valid, (y == 0) & valid
        r = {'Shapelet': FEATURE_LABELS[feature], 'Length': len(shapelet), 'Scale': scale,
             'n comp': int(comp.sum()), 'n dev': int(dev.sum()), 'n cut at zero': int(cut.sum())}
        for name, v in (('Start', s), ('End', e)):
            a, b = v[comp], v[dev]
            pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
            r.update({f'{name} comp mean': a.mean(), f'{name} comp SD': a.std(ddof=1),
                      f'{name} dev mean': b.mean(), f'{name} dev SD': b.std(ddof=1),
                      f'{name} both mean': v[valid].mean(), f'{name} both SD': v[valid].std(ddof=1),
                      f'{name} diff (comp-dev)': a.mean() - b.mean(),
                      f'{name} Welch p': stats.ttest_ind(a, b, equal_var=False).pvalue,
                      f'{name} MWU p': stats.mannwhitneyu(a, b).pvalue if (a.std() > 0 or b.std() > 0) else 1.0,
                      f'{name} d': (a.mean() - b.mean()) / pooled if pooled > 0 else np.nan})
        rows.append(r)
T = pd.DataFrame(rows)
for scale in ('pct', 'raw'):
    k = T['Scale'] == scale
    for name in ('Start', 'End'):
        T.loc[k, f'{name} Holm p'] = holm(T.loc[k, f'{name} Welch p'].values)
T.round(4).to_excel(TABLES_DIR / 'S3_Table_shapelet_timing_by_level.xlsx', index=False)

pd.set_option('display.width', 250)
for scale in ('pct', 'raw'):
    g = T[T['Scale'] == scale]
    print('==', scale)
    print(pd.DataFrame({'Shapelet': g['Shapelet'], 'Start comp': g['Start comp mean'].round(1), 'Start dev': g['Start dev mean'].round(1),
                        'diff': g['Start diff (comp-dev)'].round(1), 'p': g['Start Welch p'].round(3), 'Holm': g['Start Holm p'].round(3)}).to_string(index=False))
