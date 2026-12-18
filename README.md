# Shapelet analysis of front-crawl technique: competitive vs. developing swimmers

Code and data accompanying the PLOS ONE manuscript *PONE-D-25-33867*, "Explainable AI using Shapelet Analysis to Uncover
Differentiating Movement Patterns in Competitive and Developing Swimmers".

The repository has two parts:

1. **`1_shapelets_and_classifiers/`** learns the shapelets from the swimmers' joint and segment angles and trains the
   tree-based classifiers (Tables 1 and 2).
2. **`2_paper_figures/`** draws the figures and supplementary tables of the paper that come from data. The video frames
   (panels (a) and (b) of Figs 5-8) are not part of this repository.

## Layout

```
data/                              swimmer angle time series and proficiency labels (see data/README.md)
swimlib/                           shared code: paths and model configuration, data loading, model I/O, plotting
1_shapelets_and_classifiers/
    01_learn_shapelets.ipynb       Stage 1: learning-shapelets model of each angle; Table 1; saves the models
    02_classifiers.ipynb           Stage 2: random forest, XGBoost, decision tree over five partitions; Table 2
2_paper_figures/                   one script per figure or supplementary table
outputs/
    intermediate/shapelet_models/  the 13 trained models (written by 01, read by 02 and by the figure scripts)
    tables/                        Tables 1 and 2, feature importance, supplementary tables
    figures/                       paper figures (PNG preview and RGB/LZW TIFF)
```

## Environment

Shapelet training depends on the TensorFlow/Keras version, because `tslearn.shapelets.LearningShapelets` is trained with
Keras. The published results were produced with Python 3.9.13 and the versions pinned in `requirements.txt`
(tensorflow 2.17.0, keras 3.5.0, tslearn 0.6.3). Other versions give different shapelets from the same seeds; the notebooks
print a warning in that case and check the trained models against Table 1.

```
python -m venv venv            # Python 3.9
venv\Scripts\activate          # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

## Running

Run the steps in order. Training is seeded and deterministic on CPU with the pinned versions.

| Step | Command | Output |
|---|---|---|
| 1 | open and run `1_shapelets_and_classifiers/01_learn_shapelets.ipynb` | Table 1, the saved models |
| 2 | open and run `1_shapelets_and_classifiers/02_classifiers.ipynb` | Table 2, feature importance |
| 3 | `python 2_paper_figures/<script>.py` (from the repository root) | figures and supplementary tables |

The trained models are included in `outputs/intermediate/shapelet_models/`, so the scripts in `2_paper_figures/` can be run
without step 1. The feature-importance figure and table need step 2.

The full shapelet grid search (13 angles x 64 configurations) takes a few hours on a CPU and is off by default
(`RUN_GRID_SEARCH = False` in notebook 01). The final models do not depend on it.

## Which script produces what

| Paper item | Script | Output |
|---|---|---|
| Table 1 | `01_learn_shapelets.ipynb` | `outputs/tables/Table1.xlsx` |
| Table 2 | `02_classifiers.ipynb` | `outputs/tables/Table2.xlsx` |
| Fig 4: feature importance | `fig4_feature_importance.py` | `outputs/figures/Fig4.tif` / `.png` |
| Figs 5-8, panels (c) and (d): second shoulder, forearm, elbow, wrist shapelets | `fig5_to_8_shapelet_panels.py` | `outputs/figures/Fig5c_*` ... `Fig8d_*` |
| S1: correlation between shapelet distances | `supp_S1_correlation_matrix.py` | `S1_Fig_correlation_matrix`, `S1_correlation_matrix.xlsx` |
| S2: importance of all 12 shapelets | `supp_S2_feature_importance_table.py` | `S2_Table_feature_importance.xlsx` |
| S3: timing of each shapelet by level | `supp_S3_timing_table.py` | `S3_Table_shapelet_timing_by_level.xlsx` |
| Forearm vs. hand angle in the forearm window | `fig_forearm_hand_scatter.py` | `Fig_forearm_hand_scatter` |
| Shoulder (2nd) and forearm timing by level | `fig_shoulder2_forearm_timing_by_group.py` | `Fig_shoulder2_forearm_timing_by_group` |
| Forearm and hand angles over the stroke, by level | `analysis_forearm_hand.py` | `forearm_hand_by_level.xlsx` |

Panel (c) of Figs 5-8 shows swimmer S08 (`PANEL_C_SWIMMER` in `swimlib/config.py`).

## Notes on the method

- **Selected shapelets.** The 12 shapelets that are inputs to the classifiers are listed in `swimlib/config.py`
  (`SELECTED_SHAPELETS`). The four analysed in detail (second shoulder, forearm, elbow, wrist) were chosen after the
  importance ranking was known (see the Methods of the manuscript).
- **Evaluation.** The tree-based classifiers are evaluated on five random 39/10 train/test partitions (seeds 6624, 9686, 2,
  42, 3371). The shapelet models were trained once, on the seed-42 training swimmers, so the reported accuracy is
  optimistic and the partitions overlap.
- **Timing tables.** "Recovery start" (100% in the percent scale of S3) is the timestamp at which the hand angle becomes
  zero for good, i.e. the hand leaves the water.

## License

The code is released under the MIT License (see `LICENSE`). The data in `data/` are released under CC BY 4.0 (see `data/LICENSE`).

## Citation

Authors: May Hakim, Itay Coifman, Gera Weiss, Raziel Riemer (see `CITATION.cff`).

TODO: add the reference to the published paper and, if available, the DOI of an archived release of this repository.
