Classification using a Random Forest and a single Decision Tree. The code investigates the influence of the number of trees, maximum tree depth and minimum leaf size on classification performance. Models are evaluated primarily using validation macro-F1 across four classes: AMD, cataract, diabetes and normal.

## Directory Structure

```text
RetinaRegression/
├── README.md
├── .venv/
├── Code/
│   ├── data_no_duplicates.py
│   ├── data_validation.py
│   ├── forest.py
│   ├── evaluation.py
│   ├── fitting.py
│   ├── analysis.py
│   ├── single_decision_tree.py
│   └── resize.py
├── Data/
│   ├── dataset.csv
│   └── images/
│       ├── train/
│       ├── valid/
│       └── combined/
├── results/
│   ├── forest/
│   │   ├── forest_grid_results.csv
│   │   ├── forest_best_configurations.csv
│   │   ├── forest_worst_configurations.csv
│   │   ├── forest_performance.pdf
│   │   ├── forest_analysis_amd.pdf
│   │   └── n_estimators_<n>/
│   │       └── forest_confusion_matrix_n<n>_depth<depth>_leaf<leaf>.pdf
│   └── single_tree/
│       ├── single_tree_grid_results.csv
│       └── Single_tree confusion_matrix_no_duplicates_high_res.pdf
└── downscaled comparison/
    └── <class>_<image_name>_128x128.pdf
```

The `combined/`, `results/` and `downscaled comparison/`
directories are generated automatically by the corresponding scripts.
# Execution
Run the main workflow in this order:
python3 evaluation.py            # Train the Random Forest grid
python3 fitting.py               # Best/worst configurations and performance plot
python3 analysis.py              # Hyperparameter dependencies and AMD F1
python3 single_decision_tree.py  # Single-tree grid and comparison

# Outputs
| Script | Function and output |
|---|---|
| `data_no_duplicates.py` | Creates `Data/images/combined/` and returns the preprocessed dataset. |
| `forest.py` | Trains one Random Forest; returns parameters, training accuracy, validation macro-F1, runtime, class-specific precision/recall/F1/support and macro/weighted averages. Saves a parameter-specific confusion matrix in `results/forest/n_estimators_<n>/`. |
| `evaluation.py` | Loads the dataset once, trains every forest configuration, saves `results/forest/forest_grid_results.csv` after each experiment and prints the best configuration by macro-F1. |
| `fitting.py` | Reads the grid CSV, saves best/worst configurations per tree count as CSVs and creates `forest_performance.pdf` with macro-F1, depth, leaf size and training time. |
| `analysis.py` | Reads the grid CSV and creates `forest_analysis_amd.pdf` in `results/forest/`. Also prints training accuracy, validation macro-F1 and their difference (not a like-for-like F1 generalization gap). |
| `single_decision_tree.py` | Trains the single-tree grid, appends metrics including training/validation macro-F1 and the F1 gap to `results/single_tree/single_tree_grid_results.csv`, prints the best model's classification report and saves its confusion matrix. Creates a partial tree visualization of the first three levels. |

# Hyperparameter settings
| Parameter | Random Forest grid | Single Decision Tree grid |
|---|---|---|
| `n_estimators` | 1, 25, 50, 100, 200, 500, 1000 | 1 |
| `max_depth` | 4, 6, 8, 12, 16, 20, None | Same |
| `min_samples_leaf` | 1, 2, 5, 10, 20 | Same |
| Combinations | 245 | 35 |

