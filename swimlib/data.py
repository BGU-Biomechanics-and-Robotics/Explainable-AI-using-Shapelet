"""Loading the labels and the angle time series."""
import pandas as pd
from sklearn.model_selection import train_test_split
from tslearn.utils import to_time_series_dataset

from .config import ANGLES, DATA_DIR, SPLIT_SEED, TEST_SIZE


def load_labels():
    """One row per swimmer in the order S01-S49. `class`: 0 = Developing (rank 0-2), 1 = Competitive (rank 3-4)."""
    labels = pd.read_excel(DATA_DIR / 'labels_mapped.xlsx')
    assert list(labels['index_num']) == list(range(len(labels)))
    labels['swimmer_id'] = [f'S{i + 1:02d}' for i in labels['index_num']]
    labels['rank'] = labels['label']
    labels['class'] = (labels['rank'] >= 3).astype(int)
    return labels


def load_angles(swimmers):
    """Returns {angle: DataFrame (n_swimmers x 100)}. Empty cells (keypoint not visible, mainly in the recovery
    phase) are set to 0."""
    out = {}
    for name in ANGLES:
        X = pd.read_csv(DATA_DIR / 'angles' / f'{name}.csv', index_col='swimmer_id')
        assert list(X.index) == list(swimmers) and X.shape[1] == 100
        out[name] = X.fillna(0)
    return out


def to_tslearn(X):
    """DataFrame (n, timestamps) -> tslearn dataset (n, timestamps, 1)."""
    return to_time_series_dataset(X.values.reshape(X.shape[0], X.shape[1], 1))


def split(X, y, seed=SPLIT_SEED):
    """39 training / 10 test swimmers; returns tslearn arrays and the labels."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=seed)
    return to_tslearn(X_train), to_tslearn(X_test), y_train, y_test


def training_swimmers(swimmers, seed=SPLIT_SEED):
    """IDs of the training swimmers, in the same order as the rows of the training matrix."""
    train, _ = train_test_split(list(swimmers), test_size=TEST_SIZE, random_state=seed)
    return train
