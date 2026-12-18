"""Paths, seeds and the model/feature configuration used in the manuscript."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
OUTPUT_DIR = ROOT / 'outputs'
TABLES_DIR = OUTPUT_DIR / 'tables'
FIGURES_DIR = OUTPUT_DIR / 'figures'
MODELS_DIR = OUTPUT_DIR / 'intermediate' / 'shapelet_models'

SPLIT_SEED = 42          # the split on which the shapelet models are trained (39 train / 10 test swimmers)
TEST_SIZE = 0.2
PARTITION_SEEDS = [6624, 9686, 2, 42, 3371]   # the five train/test partitions of the tree-based classifiers
FIG4_PARTITION = 42      # the representative partition shown in Fig 4

ANGLES = [
    'shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle',               # projected joint angles
    'hand', 'upperarm', 'forearm', 'torso', 'thigh', 'shank', 'foot',   # projected segment angles (to the horizontal)
]

# angle: (n_shapelets_per_size = {length: number}, max_iter, random_state)
FINAL_CONFIGS = {
    'shoulder': ({10: 3}, 300, 123),
    'elbow':    ({10: 3}, 300, 814),
    'wrist':    ({20: 3}, 200, 34),
    'hip':      ({25: 5}, 300, 34),
    'knee':     ({20: 3}, 300, 34),
    'ankle':    ({10: 3}, 200, 123),
    'hand':     ({20: 5}, 200, 0),
    'upperarm': ({10: 5}, 200, 0),
    'forearm':  ({10: 3}, 200, 0),
    'torso':    ({15: 5}, 200, 123),
    'thigh':    ({15: 5}, 200, 0),
    'shank':    ({15: 3}, 300, 34),
    'foot':     ({25: 3}, 200, 814),
}

# Table 1 of the manuscript: (accuracy, F1), used to check the trained models
PUBLISHED_TABLE1 = {
    'shoulder': (0.9, 0.923), 'elbow': (0.9, 0.923), 'wrist': (0.7, 0.8), 'hip': (0.9, 0.909), 'knee': (0.8, 0.857),
    'ankle': (0.8, 0.8), 'hand': (0.8, 0.857), 'upperarm': (0.9, 0.923), 'forearm': (0.9, 0.923),
    'torso': (0.9, 0.923), 'thigh': (0.8, 0.8), 'shank': (1.0, 1.0), 'foot': (0.9, 0.923),
}

# feature name: (angle, shapelet index). The 12 shapelets that are inputs to the tree-based classifiers.
SELECTED_SHAPELETS = {
    'shoulder_first':  ('shoulder', 1),
    'shoulder_second': ('shoulder', 2),
    'elbow':           ('elbow', 2),
    'wrist':           ('wrist', 2),
    'hip':             ('hip', 1),
    'hand_first':      ('hand', 1),
    'hand_second':     ('hand', 2),
    'hand_third':      ('hand', 3),
    'hand_fourth':     ('hand', 4),
    'forearm':         ('forearm', 1),
    'upperarm_first':  ('upperarm', 1),
    'upperarm_second': ('upperarm', 2),
}
FEATURES = list(SELECTED_SHAPELETS)

# The four shapelets analysed in detail (Figs 5-8): figure number -> feature
DETAIL_SHAPELETS = {'Fig5': 'shoulder_second', 'Fig6': 'forearm', 'Fig7': 'elbow', 'Fig8': 'wrist'}

# Readable names for tables and figures
FEATURE_LABELS = {
    'shoulder_first': 'Shoulder (1st)', 'shoulder_second': 'Shoulder (2nd)', 'elbow': 'Elbow', 'wrist': 'Wrist',
    'hip': 'Hip', 'hand_first': 'Hand (1st)', 'hand_second': 'Hand (2nd)', 'hand_third': 'Hand (3rd)',
    'hand_fourth': 'Hand (4th)', 'forearm': 'Forearm', 'upperarm_first': 'Upper arm (1st)',
    'upperarm_second': 'Upper arm (2nd)',
}

# Swimmer shown in panel (c) of Figs 5-8: one training swimmer whose angle series has no missing values before
# the recovery phase and whose match lies close to the median position.
PANEL_C_SWIMMER = 'S08'
