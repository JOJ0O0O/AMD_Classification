# AMD Classification

Course project for FYS-STK3155/4155. The project compares image-classification
approaches for four fundus-image classes: AMD, cataract, diabetes, and normal.

The authors are Johannes Schäfers, Benedikt Schneider, and Ferdinand Nilius.

## Dataset

The project uses the AMDNet23 fundus image dataset:

> Ali, Md Aiyub (2025). “AMDNet23: Fundus Image Dataset for Age-Related Macular
> Degeneration Disease Detection”, Mendeley Data, V1.
> [doi:10.17632/yj35kjgrv3.1](https://doi.org/10.17632/yj35kjgrv3.1)

The dataset is also available on
[Kaggle](https://www.kaggle.com/datasets/orvile/macular-degeneration-disease-dataset).
The paper describing the dataset and approach is “AMDNet23: Hybrid CNN-LSTM deep
learning approach with enhanced preprocessing for age-related macular
degeneration (AMD) detection,” *Intelligent Systems with Applications*, 21
(2024).

The CNN and logistic-regression workflows read `images/combined/`. The
Random Forest workflow rebuilds that folder from `images/train/` and
`images/valid/`, excluding pixel-identical duplicates before splitting the
data. Check the current combined folder for duplicate decoded images with:

```powershell
python code\check_duplicates.py
```

The workflows use a deterministic, stratified 80/20 training/validation split
with seed 2026.

## Repository layout

```text
AMD_Classification/
├── README.md
├── requirements.txt
├── images/
│   ├── combined/
│   │   └── <class>/
│   ├── train/
│   └── valid/
├── code/
│   ├── CNN.py
│   ├── best_model.py
│   ├── check_duplicates.py
│   ├── cross_val_config.py
│   ├── evaluation.py
│   ├── final_model.py
│   ├── logistic_regression.py
│   ├── main_wo_distortion.py
│   └── random_forest/
└── results/
    ├── figures/
    ├── Grad-CAM_images/
    ├── random_forest/
    ├── tex tables/
    └── reports, metrics, CSVs, and model checkpoint
```

### What the files do

| File or directory | Purpose |
|---|---|
| `requirements.txt` | Lists the Python packages used by the project. |
| `code/CNN.py` | Defines the PyTorch convolutional neural network architecture. |
| `code/logistic_regression.py` | Defines the multinomial logistic-regression model. |
| `code/main_wo_distortion.py` | Runs the configurable cross-validation grid search and held-out evaluation for the CNN or logistic regression. |
| `code/best_model.py` | Selects the CNN training epoch with cross-validation, trains the final checkpoint, and reports validation metrics. |
| `code/final_model.py` | Evaluates the saved CNN checkpoint and generates Grad-CAM visualizations and calibration results. |
| `code/evaluation.py` | Provides shared metric, confusion-matrix, and plotting helpers; can regenerate the CNN training-history plot. |
| `code/cross_val_config.py` | Sets the image size, number of folds, and model-search parameter grids. |
| `code/check_duplicates.py` | Checks `images/combined/` for images with identical decoded pixel content. |
| `code/random_forest/` | Contains the Random Forest and single-decision-tree workflows, plus data-validation and image-resizing utilities. |

`images/combined/` is read directly by the CNN and logistic-regression
workflows. The Random Forest data loader recreates it from `images/train/` and
`images/valid/` to remove duplicate images before splitting. The `results/`
folders contain generated reports, checkpoints, figures, and analysis outputs.

## Setup

Use Python 3.9 or newer and install the dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

## Run the workflows

Run commands from the repository root. The grid-search workflow defaults to the
CNN; pass `logreg` to run logistic regression instead:

```powershell
python code\main_wo_distortion.py           # CNN grid search
python code\main_wo_distortion.py logreg     # Logistic-regression grid search
```

These searches use stratified cross-validation on the training portion of the
data and evaluate the selected estimator on the held-out validation split.
They write text reports, confusion-matrix images, and LaTeX metric tables under
`results/`.

The selected-CNN workflow performs three-fold cross-validation to select an
epoch, trains the final checkpoint, then evaluates it on the held-out split:

```powershell
python code\best_model.py
```

It saves `results/best_model_final.pt` and its report, cross-validation history,
and per-image validation confidence data. To evaluate that checkpoint and
generate Grad-CAM overlays and reliability diagrams:

```powershell
python code\final_model.py
```

Regenerate the training-history plot from the saved cross-validation CSV with:

```powershell
python code\evaluation.py
```

Run the Random Forest grid before its analysis scripts; it evaluates 245
parameter combinations and may take a long time:

```powershell
python code\random_forest\evaluation.py
python code\random_forest\fitting.py
python code\random_forest\analysis.py
```

Run the separate single-decision-tree grid with:

```powershell
python code\random_forest\single_decision_tree.py
```

## Reported metrics

The reports include accuracy, macro-averaged precision, recall and F1, per-class
metrics, and confusion matrices. The CNN's saved final evaluation also reports
calibration summaries and generates per-class reliability diagrams.
