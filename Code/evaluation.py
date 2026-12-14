"""
Evaluation helpers for the AMDNet23 classification project: confusion-matrix
plot and class-wise recall, precision and F1-score with uncertainties,
written as a LaTeX table.

Uncertainties (as described in the report):
    - recall, precision, accuracy: binomial standard error sqrt(p(1-p)/n) with
      n = TP+FN (recall), n = TP+FP (precision), n = test-set size (accuracy)
    - F1: Gaussian error propagation of recall and precision
All values are rounded with uncertainties.ufloat to two significant digits of
the uncertainty.
"""

import math
import warnings
from typing import NamedTuple
from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from uncertainties import ufloat


# Colour map of the example confusion matrix: near-white to muted navy.
# Anchor colours were read off the colour bar of the example figure.
CONFUSION_CMAP = LinearSegmentedColormap.from_list(
    "confusion_blues",
    ["#f8fbff", "#e1eaf6", "#cbdaec", "#abc9de", "#83add2",
     "#6291c1", "#4771b0", "#315298", "#1d3067"],
)

# Names used in figure file names and table captions.
MODEL_LABELS = {
    "cnn": "CNN",
    "logreg": "logistic regression",
    "rf": "random forest",
}


def binomial_error(p, n):
    """
    Standard error sqrt(p(1-p)/n) of a proportion p estimated from n samples.
    Returns nan if n = 0 or p is undefined.

    Date: 2026-11-30.
    Written by: Claude Opus 5.5 (Anthropic).
    Level: TODO - set after testing and validating it yourself.
    """
    if n == 0 or math.isnan(p):
        return math.nan
    return math.sqrt(p * (1 - p) / n)


def class_metrics(conf_mat):
    """
    Compute class-wise recall, precision and F1-score with uncertainties, and
    the accuracy with its uncertainty, from a confusion matrix whose rows are
    the true labels and whose columns are the predicted labels.

    TP = diagonal element, FN = rest of the row, FP = rest of the column.

    Returns:
        A list with one dict per class, each mapping "recall", "precision" and
        "f1" to a (value, uncertainty) tuple, and the (value, uncertainty)
        tuple of the accuracy. Undefined values (e.g. precision of a class
        that is never predicted) are nan.

    Date: 2026-11-30.
    Written by: Claude Opus 5.5 (Anthropic).
    Level: TODO - set after testing and validating it yourself.
    """
    conf_mat = np.asarray(conf_mat)
    tp = np.diag(conf_mat)
    fn = conf_mat.sum(axis=1) - tp
    fp = conf_mat.sum(axis=0) - tp

    metrics = []
    for i in range(len(tp)):
        n_recall = tp[i] + fn[i]
        n_precision = tp[i] + fp[i]
        recall = tp[i] / n_recall if n_recall > 0 else math.nan
        precision = tp[i] / n_precision if n_precision > 0 else math.nan
        d_recall = binomial_error(recall, n_recall)
        d_precision = binomial_error(precision, n_precision)

        if math.isnan(recall) or math.isnan(precision) or recall + precision == 0:
            f1 = d_f1 = math.nan
        else:
            f1 = 2 * precision * recall / (precision + recall)
            # Gaussian error propagation, see report:
            # dF1/dR = 2 P^2 / (P+R)^2,  dF1/dP = 2 R^2 / (P+R)^2
            df1_drecall = 2 * precision**2 / (precision + recall) ** 2
            df1_dprecision = 2 * recall**2 / (precision + recall) ** 2
            d_f1 = math.sqrt(
                (df1_drecall * d_recall) ** 2 + (df1_dprecision * d_precision) ** 2
            )

        metrics.append({
            "recall": (recall, d_recall),
            "precision": (precision, d_precision),
            "f1": (f1, d_f1),
        })

    n_total = conf_mat.sum()
    accuracy = tp.sum() / n_total
    return metrics, (accuracy, binomial_error(accuracy, n_total))


def format_ufloat(value, error):
    """
    Format value +- error for LaTeX math mode with uncertainties.ufloat,
    rounded to two significant digits of the uncertainty. Undefined values
    are written as "--".

    Date: 2026-11-30.
    Written by: Claude Opus 5.5 (Anthropic).
    Level: TODO - set after testing and validating it yourself.
    """
    if math.isnan(value) or math.isnan(error):
        return "--"
    with warnings.catch_warnings():
        # ufloat warns for an uncertainty of exactly 0 (p = 0 or p = 1).
        warnings.simplefilter("ignore", UserWarning)
        return f"${ufloat(value, error):.2uL}$"


def write_metrics_table(conf_mat, class_names, model_name, tex_path):
    """
    Write class-wise recall, precision and F1-score (value +- uncertainty) and
    the accuracy as a LaTeX table to tex_path.

    Date: 2026-11-30.
    Written by: Claude Opus 5.5 (Anthropic).
    Level: TODO - set after testing and validating it yourself.
    """
    metrics, (accuracy, d_accuracy) = class_metrics(conf_mat)
    model_label = MODEL_LABELS.get(model_name, model_name)

    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        rf"    \caption{{Class-wise recall $R$, precision $P$ and $F_1$-score of the "
        rf"{model_label} on the test set. Uncertainties of $R$ and $P$ are "
        r"binomial standard errors, the uncertainty of $F_1$ follows from "
        r"Gaussian error propagation.}",
        rf"    \label{{tab:metrics_{model_name}}}",
        r"    \begin{tabular}{lccc}",
        r"        \hline",
        r"        \textbf{Class} & \textbf{Recall $R$} & \textbf{Precision $P$} & \textbf{$F_1$-score} \\",
        r"        \hline",
    ]
    for name, metric in zip(class_names, metrics):
        cells = [format_ufloat(*metric[key]) for key in ("recall", "precision", "f1")]
        escaped_name = name.replace("_", r"\_")
        lines.append(f"        {escaped_name} & " + " & ".join(cells) + r" \\")
    lines += [
        r"        \hline",
        rf"        \multicolumn{{4}}{{l}}{{Accuracy: {format_ufloat(accuracy, d_accuracy)}}} \\",
        r"        \hline",
        r"    \end{tabular}",
        r"\end{table}",
    ]

    tex_path = Path(tex_path)
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_confusion_matrix(conf_mat, class_names, figure_path):
    """
    Plot the confusion matrix (true label vs. predicted label) in the style
    of the example figure (CONFUSION_CMAP, counts in every cell, colour bar)
    and save it as PDF and PNG.

    Date: 2026-11-30.
    Written by: Claude Opus 5.5 (Anthropic).
    Level: TODO - set after testing and validating it yourself.
    """
    figure_path = Path(figure_path)
    figure_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots()
    display = ConfusionMatrixDisplay(confusion_matrix=conf_mat, display_labels=class_names)
    display.plot(cmap=CONFUSION_CMAP, ax=ax, colorbar=True, values_format="d")
    fig.tight_layout()
    fig.savefig(figure_path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(figure_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_evaluation(actual, predicted, class_names, model_name, output_stem):
    """
    Build the confusion matrix from true and predicted labels, save its plot
    (<output_stem>_confusion_matrix.pdf/.png) and the LaTeX metrics table
    (<output_stem>_metrics.tex). Returns the confusion matrix.

    Date: 2026-11-30.
    Written by: Claude Opus 5.5 (Anthropic).
    Level: TODO - set after testing and validating it yourself.
    """
    output_stem = Path(output_stem)
    # labels=... keeps all classes in the matrix, even if one is never predicted.
    conf_mat = confusion_matrix(actual, predicted, labels=list(range(len(class_names))))
    plot_confusion_matrix(
        conf_mat, class_names,
        output_stem.with_name(output_stem.name + "_confusion_matrix"),
    )
    write_metrics_table(
        conf_mat, class_names, model_name,
        output_stem.with_name(output_stem.name + "_metrics.tex"),
    )
    return conf_mat

HISTORY_START = "=== BEST_MODEL_HISTORY ==="
HISTORY_END = "=== END_BEST_MODEL_HISTORY ==="
HISTORY_HEADER = "Epoch,TrainLoss,TrainAccuracy,TestLoss,TestAccuracy"


class CrossValidationHistory(NamedTuple):
    epochs: np.ndarray
    folds: list[int]
    train_accuracy: np.ndarray
    test_accuracy: np.ndarray
    train_loss: np.ndarray
    test_loss: np.ndarray


def read_latest_history(path: Path) -> dict[str, list[float]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    starts = [index for index, line in enumerate(lines) if line.strip() == HISTORY_START]
    if not starts:
        raise ValueError(f"No training history found in {path}")

    start = starts[-1]
    try:
        end = next(
            index
            for index in range(start + 1, len(lines))
            if lines[index].strip() == HISTORY_END
        )
    except StopIteration as error:
        raise ValueError(f"The latest training history in {path} is incomplete") from error

    try:
        header = lines.index(HISTORY_HEADER, start + 1, end)
    except ValueError as error:
        raise ValueError(f"Training history in {path} has no expected CSV header") from error

    reader = csv.DictReader(lines[header:end])
    columns = {
        "Epoch": [],
        "TrainLoss": [],
        "TrainAccuracy": [],
        "TestLoss": [],
        "TestAccuracy": [],
    }
    for row in reader:
        try:
            for column in columns:
                columns[column].append(float(row[column]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid training-history row in {path}: {row}") from error

    if not columns["Epoch"]:
        raise ValueError(f"Training history in {path} contains no epoch rows")
    return columns


def read_cross_validation_history(path: Path) -> CrossValidationHistory:
    required_columns = {
        "Fold",
        "Epoch",
        "TrainAccuracy",
        "TestAccuracy",
        "TrainLoss",
        "TestLoss",
    }
    results: dict[int, dict[int, tuple[float, float, float, float]]] = {}

    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                f"Cross-validation CSV {path} must contain "
                f"{', '.join(sorted(required_columns))}"
            )
        for row in reader:
            fold = int(row["Fold"])
            epoch = int(row["Epoch"])
            train_accuracy = float(row["TrainAccuracy"])
            test_accuracy = float(row["TestAccuracy"])
            train_loss = float(row["TrainLoss"])
            test_loss = float(row["TestLoss"])
            if not 0 <= train_accuracy <= 1 or not 0 <= test_accuracy <= 1:
                raise ValueError(
                    f"Accuracies in {path} must be between 0 and 1; "
                    f"got fold {fold}, epoch {epoch}"
                )
            if train_loss < 0 or test_loss < 0:
                raise ValueError(
                    f"Losses in {path} must be non-negative; "
                    f"got fold {fold}, epoch {epoch}"
                )
            fold_results = results.setdefault(fold, {})
            if epoch in fold_results:
                raise ValueError(f"Duplicate fold {fold}, epoch {epoch} in {path}")
            fold_results[epoch] = (
                train_accuracy,
                test_accuracy,
                train_loss,
                test_loss,
            )

    if len(results) < 2:
        raise ValueError(f"At least two folds are required in {path}")

    folds = sorted(results)
    epochs = sorted(set.union(*(set(results[fold]) for fold in folds)))
    if epochs != list(range(1, epochs[-1] + 1)):
        raise ValueError(f"Epochs in {path} must run consecutively from 1")
    if any(set(results[fold]) != set(epochs) for fold in folds):
        raise ValueError(f"Every fold in {path} must have results for the same epochs")

    train_accuracy = np.asarray(
        [[results[fold][epoch][0] for epoch in epochs] for fold in folds]
    )
    test_accuracy = np.asarray(
        [[results[fold][epoch][1] for epoch in epochs] for fold in folds]
    )
    train_loss = np.asarray(
        [[results[fold][epoch][2] for epoch in epochs] for fold in folds]
    )
    test_loss = np.asarray(
        [[results[fold][epoch][3] for epoch in epochs] for fold in folds]
    )
    if not all(
        np.all(np.isfinite(values))
        for values in (train_accuracy, test_accuracy, train_loss, test_loss)
    ):
        raise ValueError(f"Non-finite metrics found in {path}")

    return CrossValidationHistory(
        np.asarray(epochs),
        folds,
        train_accuracy,
        test_accuracy,
        train_loss,
        test_loss,
    )


def plot_history(history: CrossValidationHistory, output_path: Path) -> None:
    """Plot mean CV training/test accuracy and loss with fold standard deviation.
    This function was written with the help of AI based on code by me, with later human modifications and verification.
    This therefore corresponds to useage level 3
    Date: 2026-12-09 -JS
    Tool: ChatGPT 6.1 - Luna accessed through VSCode plugin
    
    """
    epochs = history.epochs
    train_accuracy = history.train_accuracy * 100
    test_accuracy = history.test_accuracy * 100
    train_accuracy_mean = train_accuracy.mean(axis=0)
    train_accuracy_std = train_accuracy.std(axis=0, ddof=1)
    test_accuracy_mean = test_accuracy.mean(axis=0)
    test_accuracy_std = test_accuracy.std(axis=0, ddof=1)
    train_loss_mean = history.train_loss.mean(axis=0)
    train_loss_std = history.train_loss.std(axis=0, ddof=1)
    test_loss_mean = history.test_loss.mean(axis=0)
    test_loss_std = history.test_loss.std(axis=0, ddof=1)
    best_index = int(np.argmax(test_accuracy_mean))
    best_epoch = int(epochs[best_index])

    train_accuracy_color =  "#1d3067"
    test_accuracy_color = "#83add2"
    train_loss_color =  "#1d3067"
    test_loss_color = "#83add2"
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharex=True)

    accuracy_axis = axes[0]
    accuracy_axis.fill_between(
        epochs,
        np.clip(train_accuracy_mean - train_accuracy_std, 0, 100),
        np.clip(train_accuracy_mean + train_accuracy_std, 0, 100),
        color=train_accuracy_color,
        alpha=0.13,
        label="Training accuracy ±1 SD",
        zorder=1,
    )
    accuracy_axis.fill_between(
        epochs,
        np.clip(test_accuracy_mean - test_accuracy_std, 0, 100),
        np.clip(test_accuracy_mean + test_accuracy_std, 0, 100),
        color=test_accuracy_color,
        alpha=0.12,
        label="Test accuracy ±1 SD",
        zorder=1,
    )
    accuracy_axis.plot(
        epochs,
        train_accuracy_mean,
        color=train_accuracy_color,
        linewidth=2.6,
        label="Mean training accuracy",
        zorder=3,
    )
    accuracy_axis.plot(
        epochs,
        test_accuracy_mean,
        color=test_accuracy_color,
        linewidth=2.4,
        label="Mean test accuracy",
        zorder=3,
    )
    accuracy_axis.set_title(
        "Training and test accuracy", fontsize=16, fontweight="bold", pad=10
    )
    accuracy_axis.set_ylabel("Accuracy (%)", fontsize=16, fontweight="bold")
    accuracy_axis.set_ylim(0, 100)
    accuracy_axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))

    loss_axis = axes[1]
    loss_axis.fill_between(
        epochs,
        np.clip(train_loss_mean - train_loss_std, 0, None),
        train_loss_mean + train_loss_std,
        color=train_loss_color,
        alpha=0.12,
        label="Training loss ±1 SD",
        zorder=1,
    )
    loss_axis.fill_between(
        epochs,
        np.clip(test_loss_mean - test_loss_std, 0, None),
        test_loss_mean + test_loss_std,
        color=test_loss_color,
        alpha=0.12,
        label="Test loss ±1 SD",
        zorder=1,
    )
    loss_axis.plot(
        epochs,
        train_loss_mean,
        color=train_loss_color,
        linewidth=2.4,
        label="Mean training loss",
        zorder=3,
    )
    loss_axis.plot(
        epochs,
        test_loss_mean,
        color=test_loss_color,
        linewidth=2.4,
        label="Mean test loss",
        zorder=3,
    )
    loss_axis.set_title("Training and test loss", fontsize=16, fontweight="bold", pad=10)
    loss_axis.set_ylabel("Cross-entropy loss", fontsize=16, fontweight="bold")

    for axis in axes:
        axis.axvline(
            best_epoch,
            color="#4A5568",
            linestyle="--",
            linewidth=1.1,
            alpha=0.8,
            label=f"Selected epoch ({best_epoch})",
            zorder=2,
        )
        axis.set_xlabel("Epoch", fontsize=16, fontweight="bold")
        axis.set_xlim(epochs[0], epochs[-1])
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        axis.grid(axis="y", color="#DCE3EA", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    legend_options = {
        "loc": "upper center",
        "bbox_to_anchor": (0.5, -0.18),
        "frameon": False,
        "fontsize": 15,
        "ncol": 2,
    }
    accuracy_axis.legend(**legend_options)
    loss_axis.legend(**legend_options)
    figure.suptitle(
        f"{len(history.folds)}-Fold Cross-Validation (Mean ± 1 SD)",
        fontsize=18,
        fontweight="bold",
        y=0.96,
    )
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.27, top=0.86, wspace=0.25)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    results_dir = project_root / "results"
    history_path = results_dir / "best_model_cross_validation.csv"
    output_path = results_dir / "figures" / "best_model_training_history.png"
    history = read_cross_validation_history(history_path)
    plot_history(history, output_path)
    print(f"Cross-validation accuracy/loss plot saved to: {output_path}")


if __name__ == "__main__":
    main()