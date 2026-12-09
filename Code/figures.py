import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HISTORY_START = "=== BEST_MODEL_HISTORY ==="
HISTORY_END = "=== END_BEST_MODEL_HISTORY ==="
HISTORY_HEADER = "Epoch,TrainLoss,TrainAccuracy,TestLoss,TestAccuracy"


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


def plot_history(history: dict[str, list[float]], output_path: Path) -> None:
    """
    Plot the training history (loss and accuracy per epoch) and save it as PDF and PNG.

    Date: 2026-12-07.
    Written by: Chat-GPT 6.2 Luna.
    Level: 3, the function was writtten by AI, augmented and verified by me. -JS
    """
    epochs = np.asarray(history["Epoch"])
    train_accuracy = np.asarray(history["TrainAccuracy"]) * 100
    test_accuracy = np.asarray(history["TestAccuracy"]) * 100
    train_loss = np.asarray(history["TrainLoss"])
    test_loss = np.asarray(history["TestLoss"])

    figure, (accuracy_axis, loss_axis) = plt.subplots(1, 2, figsize=(13, 5))

    train_accuracy_line, = accuracy_axis.plot(
        epochs, train_accuracy, markersize=3, label="Training accuracy",color = "#1d3067"
    )
    test_accuracy_line, = accuracy_axis.plot(
        epochs, test_accuracy, markersize=3, label="Validation accuracy", color =  "#83add2"
    )
    best_train_accuracy = int(np.argmax(train_accuracy))
    best_test_accuracy = int(np.argmax(test_accuracy))
    accuracy_axis.scatter(
        epochs[best_train_accuracy],
        train_accuracy[best_train_accuracy],
        marker="*",
        s=150,
        color=train_accuracy_line.get_color(),
        label=f"Best training accuracy (epoch {int(epochs[best_train_accuracy])})",
        zorder=3,
    )
    accuracy_axis.scatter(
        epochs[best_test_accuracy],
        test_accuracy[best_test_accuracy],
        marker="*",
        s=150,
        color=test_accuracy_line.get_color(),
        label=f"Best validation accuracy (epoch {int(epochs[best_test_accuracy])})",
        zorder=3,
    )
    accuracy_axis.set_title("Accuracy per epoch", fontsize=20)
    accuracy_axis.set_xlabel("Epoch", fontsize=14)
    accuracy_axis.set_ylabel("Accuracy (%)", fontsize=14)
    accuracy_axis.grid(True, alpha=0.3)
    accuracy_axis.legend(fontsize=14)

    train_loss_line, = loss_axis.plot(
        epochs, train_loss, markersize=3, label="Training loss", color = "#1d3067"
    )
    test_loss_line, = loss_axis.plot(
        epochs, test_loss, markersize=3, label="Validation loss", color =  "#83add2"
    )
    best_train_loss = int(np.argmin(train_loss))
    best_test_loss = int(np.argmin(test_loss))
    loss_axis.scatter(
        epochs[best_train_loss],
        train_loss[best_train_loss],
        marker="*",
        s=150,
        color=train_loss_line.get_color(),
        label=f"Best training loss (epoch {int(epochs[best_train_loss])})",
        zorder=3,
    )
    loss_axis.scatter(
        epochs[best_test_loss],
        test_loss[best_test_loss],
        marker="*",
        s=150,
        color=test_loss_line.get_color(),
        label=f"Best validation loss (epoch {int(epochs[best_test_loss])})",
        zorder=3,
    )
    loss_axis.set_title("Loss per epoch", fontsize=20)
    loss_axis.set_xlabel("Epoch", fontsize=14)
    loss_axis.set_ylabel("Cross-entropy loss", fontsize=14)
    loss_axis.grid(True, alpha=0.3)
    loss_axis.legend(fontsize=14)

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    results_dir = project_root / "results"
    history_path = results_dir / "best_model_results.txt"
    output_path = results_dir / "best_model_training_history.png"
    history = read_latest_history(history_path)
    plot_history(history, output_path)
    print(f"Training-history plot saved to: {output_path}")


if __name__ == "__main__":
    main()