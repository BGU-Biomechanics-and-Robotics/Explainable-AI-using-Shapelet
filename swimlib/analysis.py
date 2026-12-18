"""Helpers shared by the figure and table scripts: loading everything, shapelet windows, recovery start, statistics."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
import pandas as pd

from .config import SELECTED_SHAPELETS, SPLIT_SEED
from .data import load_labels, load_angles, split, to_tslearn, training_swimmers
from .models import load_model


class Context:
    """Labels, angle series, trained shapelet models and the training-swimmer windows of every selected shapelet."""

    def __init__(self):
        self.labels = load_labels()
        self.swimmers = list(self.labels['swimmer_id'])
        self.y = self.labels['class'].values
        self.angles = load_angles(self.swimmers)
        self.models = {a: load_model(a) for a in sorted({a for a, _ in SELECTED_SHAPELETS.values()})}
        self.train_ids = training_swimmers(self.swimmers, SPLIT_SEED)
        self.y_train = self.labels.set_index('swimmer_id').loc[self.train_ids, 'class'].values

    def train_matrix(self, angle):
        """Training swimmers' series of an angle as a tslearn array (same row order as train_ids)."""
        X_train, _, _, _ = split(self.angles[angle], self.y, SPLIT_SEED)
        return X_train

    def shapelet(self, feature):
        """(shapelet values, start of the closest subsequence of every training swimmer)."""
        angle, idx = SELECTED_SHAPELETS[feature]
        model = self.models[angle]
        return model.shapelets_[idx].ravel(), model.locate(self.train_matrix(angle))[:, idx]

    def distances_all(self, feature):
        """Distance of all 49 swimmers to a shapelet."""
        angle, idx = SELECTED_SHAPELETS[feature]
        return self.models[angle].transform(to_tslearn(self.angles[angle]))[:, idx]


def zero_stretch_start(series, after=40):
    """Start of the longest stretch of zeros (keypoint not visible) at or after `after`; len(series) if none."""
    z = np.isnan(series) | (series == 0)
    best_len, best_start, i = 0, len(series), 0
    while i < len(series):
        if z[i] and i >= after:
            j = i
            while j < len(series) and z[j]:
                j += 1
            if j - i > best_len:
                best_len, best_start = j - i, i
            i = j
        else:
            i += 1
    return best_start


def recovery_start(ctx, angle='hand'):
    """Per swimmer: timestamp at which the angle's series becomes zero for good. With the hand angle this is the start
    of recovery (the hand exits the water), the 100% reference of the timing tables."""
    raw = pd.read_csv(os.path.join(os.path.dirname(__file__), '..', 'data', 'angles', f'{angle}.csv'), index_col=0)
    return raw.apply(lambda r: zero_stretch_start(r.values.astype(float)), axis=1)


def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m, adjusted, running = len(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted
