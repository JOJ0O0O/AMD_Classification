import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import csv
import random
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from CNN import CNN
from cross_val_config import image_size, n_folds
from evaluation import save_evaluation

#Set constant seed for reproducitbility
seed = 2026
batch_size = 64
epochs = 200
learning_rate = 0.001
#Pytorch setup and settings for files
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
project_root = Path(__file__).resolve().parent.parent
results_path = project_root / "results" / "best_model_results.txt"
checkpoint_path = results_path.parent / "best_model_final.pt"
cross_validation_path = results_path.parent / "best_model_cross_validation.csv"
confidence_path = results_path.parent / "best_model_validation_confidence.csv"
history_start = "=== BEST_MODEL_HISTORY ==="
history_end = "=== END_BEST_MODEL_HISTORY ==="


def set_seed(value):
    """
    Set the seed for all relevant random number generators to ensure reproducibility.
    This function was partly written by AI based on code by me.
    This therefore corresponds to useage level 2 
    2026-12-09 -JS
    """
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def make_loader(dataset, shuffle=False, loader_seed=seed):
    """
    Create loaders for the given dataset with specified batch size and shuffle option.
    This function was partly written by AI based on code by me.
    This therefore corresponds to useage level 2 
    2026-12-09 -JS
    """
    generator = torch.Generator()
    generator.manual_seed(loader_seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def evaluate(model, data_loader, criterion):
    """
    Evaluate the model on the given data loader using the specified loss criterion.
    This function was partly written by AI based on code by me.
    This therefore corresponds to useage level 2 
    2026-12-09 -JS
    """
    total_loss = 0.0
    correct = 0
    total = 0
    model.eval()

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    if total == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    return total_loss / total, correct / total


def train_epoch(model, data_loader, criterion, optimizer):
    """
    Single training epch for one model of the CV using the provided data loader, loss criterion, and optimizer.
    This function was partly written by AI based on code by me.
    This therefore corresponds to useage level 2
    2026-12-09 -JS
    """
    model.train()
    for images, labels in data_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()


def run_cross_validation(training_dataset, targets, progress):
    """
    Set the seed for all relevant random number generators to ensure reproducibility.
    This function was written by AI based on code by me, with later human modifications and verification.
    This therefore corresponds to useage level 3
    2026-12-09 -JS
    """
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_results = []

    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(np.zeros(len(targets)), targets), start=1
    ):
        progress.set_description(f"Cross-validation fold {fold}/{n_folds}")
        set_seed(seed + fold)
        train_loader = make_loader(
            Subset(training_dataset, train_indices), shuffle=True, loader_seed=seed + fold
        )
        train_eval_loader = make_loader(Subset(training_dataset, train_indices))
        test_loader = make_loader(Subset(training_dataset, test_indices))
        model = CNN(
            channels=(32, 64, 128),
            kernel_size=3,
            hidden_features=128,
        ).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.0)

        for epoch in range(1, epochs + 1):
            train_epoch(model, train_loader, criterion, optimizer)
            train_loss, train_accuracy = evaluate(model, train_eval_loader, criterion)
            test_loss, test_accuracy = evaluate(model, test_loader, criterion)
            fold_results.append(
                {
                    "Fold": fold,
                    "Epoch": epoch,
                    "TrainLoss": train_loss,
                    "TrainAccuracy": train_accuracy,
                    "TrainError": 1.0 - train_accuracy,
                    "TestLoss": test_loss,
                    "TestAccuracy": test_accuracy,
                    "TestError": 1.0 - test_accuracy,
                }
            )
            progress.update(1)
            progress.set_postfix(
                phase="CV",
                epoch=f"{epoch}/{epochs}",
                train_error=f"{1.0 - train_accuracy:.2%}",
                test_error=f"{1.0 - test_accuracy:.2%}",
            )

    with cross_validation_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fold_results[0].keys())
        writer.writeheader()
        writer.writerows(fold_results)

    mean_test_accuracy = np.asarray(
        [
            np.mean(
                [
                    result["TestAccuracy"]
                    for result in fold_results
                    if result["Epoch"] == epoch
                ]
            )
            for epoch in range(1, epochs + 1)
        ]
    )
    best_epoch = int(np.argmax(mean_test_accuracy)) + 1
    return fold_results, mean_test_accuracy, best_epoch


def main():
    """
    Run cross validation procedure to determine the best number of epochs for training the CNN model, then train the model on the full training dataset using that number of epochs, and finally evaluate the model on the validation dataset.
    This function was written by AI based on code by me, with later human modifications and verification.
    This therefore corresponds to useage level 3
    2026-12-09 -JS
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    transform = transforms.Compose(
        [
            transforms.Resize(max(image_size)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.485, 0.456, 0.406),
                (0.229, 0.224, 0.225),
            ),
        ]
    )
    combined_dataset = datasets.ImageFolder(
        project_root / "images" / "combined", transform=transform
    )
    if not combined_dataset.samples:
        raise ValueError(f"No images found in {combined_dataset.root}")

    all_targets = np.asarray(combined_dataset.targets)
    class_counts = np.bincount(all_targets, minlength=len(combined_dataset.classes))
    if np.any(class_counts < 5):
        raise ValueError("Each class must contain at least five images to split")

    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    train_indices, validation_indices = next(
        split.split(np.zeros(len(all_targets)), all_targets)
    )
    training_dataset = Subset(combined_dataset, train_indices.tolist())
    validation_dataset = Subset(combined_dataset, validation_indices.tolist())
    training_targets = all_targets[train_indices]
    class_names = combined_dataset.classes

    with tqdm(
        total=n_folds * epochs + epochs,
        desc="Overall training progress",
        unit="epoch",
    ) as progress:
        fold_results, mean_test_accuracy, best_epoch = run_cross_validation(
            training_dataset, training_targets, progress
        )
        best_mean_accuracy = float(mean_test_accuracy[best_epoch - 1])
        best_mean_train_loss = float(
            np.mean(
                [
                    result["TrainLoss"]
                    for result in fold_results
                    if result["Epoch"] == best_epoch
                ]
            )
        )
        best_mean_train_accuracy = float(
            np.mean(
                [
                    result["TrainAccuracy"]
                    for result in fold_results
                    if result["Epoch"] == best_epoch
                ]
            )
        )
        best_mean_test_loss = float(
            np.mean(
                [
                    result["TestLoss"]
                    for result in fold_results
                    if result["Epoch"] == best_epoch
                ]
            )
        )

        progress.total = progress.n + best_epoch
        progress.set_description("Final full-data training")
        progress.refresh()

        set_seed(seed + n_folds + 1)
        model = CNN(
            channels=(32, 64, 128),
            kernel_size=3,
            hidden_features=128,
        ).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.0)
        full_train_loader = make_loader(training_dataset, shuffle=True, loader_seed=seed)
        for epoch in range(1, best_epoch + 1):
            train_epoch(model, full_train_loader, criterion, optimizer)
            progress.update(1)
            progress.set_postfix(phase="final", epoch=f"{epoch}/{best_epoch}")

        torch.save(
            {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
            checkpoint_path,
        )

    validation_loader = make_loader(validation_dataset)
    actual = []
    predicted = []
    confidences = []
    model.eval()
    with torch.no_grad():
        for images, labels in validation_loader:
            logits = model(images.to(device))
            probabilities = torch.softmax(logits, dim=1)
            confidence, predictions = probabilities.max(dim=1)
            actual.extend(labels.tolist())
            predicted.extend(predictions.cpu().tolist())
            confidences.extend(confidence.cpu().tolist())

    class_ids = list(range(len(class_names)))
    accuracy = accuracy_score(actual, predicted)
    metrics = {
        "Accuracy": accuracy,
        "Precision": precision_score(actual, predicted, average="macro", zero_division=0),
        "Sensitivity_recall": recall_score(
            actual, predicted, average="macro", zero_division=0
        ),
        "F1_score": f1_score(actual, predicted, average="macro", zero_division=0),
    }
    report = classification_report(
        actual,
        predicted,
        labels=class_ids,
        target_names=class_names,
        zero_division=0,
    )
    matrix = save_evaluation(
        actual,
        predicted,
        class_names,
        "cnn",
        results_path.parent / "best_model",
    )

    with confidence_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Image", "Actual", "Predicted", "MaxSoftmaxConfidence"])
        validation_samples = [
            combined_dataset.samples[index] for index in validation_indices
        ]
        writer.writerows(
            (
                Path(path).name,
                class_names[actual_label],
                class_names[predicted_label],
                confidence,
            )
            for (path, _), actual_label, predicted_label, confidence in zip(
                validation_samples, actual, predicted, confidences
            )
        )

    with results_path.open("a", encoding="utf-8") as history_file:
        history_file.write(
            f"\n{history_start}\n"
            f"Seed,{seed}\n"
            f"Image size,{image_size}\n"
            f"Batch size,{batch_size}\n"
            f"Epochs,{epochs}\n"
            "Epoch,TrainLoss,TrainAccuracy,TestLoss,TestAccuracy\n"
        )
        for epoch in range(1, epochs + 1):
            epoch_results = [
                result for result in fold_results if result["Epoch"] == epoch
            ]
            history_file.write(
                f"{epoch},"
                f"{np.mean([result['TrainLoss'] for result in epoch_results]):.17g},"
                f"{np.mean([result['TrainAccuracy'] for result in epoch_results]):.17g},"
                f"{np.mean([result['TestLoss'] for result in epoch_results]):.17g},"
                f"{mean_test_accuracy[epoch - 1]:.17g}\n"
            )
        history_file.write(f"{history_end}\n")

    with results_path.open("a", encoding="utf-8") as file, redirect_stdout(file):
        print("\n=== FINAL RESULTS FROM FULL-TRAINING-DATA MODEL ===")
        print(f"Seed: {seed}")
        print(f"Selected epoch by mean {n_folds}-fold test accuracy: {best_epoch}")
        print(f"Mean fold training loss at selected epoch: {best_mean_train_loss:.8f}")
        print(f"Mean fold training accuracy at selected epoch: {best_mean_train_accuracy:.2%}")
        print(f"Mean fold test loss at selected epoch: {best_mean_test_loss:.8f}")
        print(f"Mean fold test accuracy at selected epoch: {best_mean_accuracy:.2%}")
        print(f"Cross-validation details: {cross_validation_path}")
        print(f"Checkpoint: {checkpoint_path}")
        print(f"Data source: {project_root / 'images' / 'combined'} (stratified 80/20 split)")
        print(f"Image size: {image_size}, batch size: {batch_size}")
        print(f"\nValidation accuracy: {accuracy:.2%}\n")
        print(metrics)
        print(f"\nMean validation max-softmax confidence: {np.mean(confidences):.2%}")
        print(f"Median validation max-softmax confidence: {np.median(confidences):.2%}")
        print(f"Validation max-softmax confidence std: {np.std(confidences):.2%}")
        print(f"Per-image confidence values: {confidence_path}")
        print("\nPer-class classification report (recall is sensitivity):")
        print(report)
        print("Confusion Matrix (rows = actual, columns = predicted):")
        print("Actual \\ Predicted\t" + "\t".join(class_names))
        for class_name, row in zip(class_names, matrix):
            print(class_name + "\t" + "\t".join(map(str, row)))

    print(f"Validation accuracy: {accuracy:.2%}")
    print(f"Mean max-softmax confidence: {np.mean(confidences):.2%}")
    print(f"Full report: {results_path}")


if __name__ == "__main__":
    main()
