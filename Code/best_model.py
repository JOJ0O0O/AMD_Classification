import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from CNN import CNN
from logistic_regression import LogisticRegression
from pathlib import Path
from skorch import NeuralNetClassifier
from skorch.callbacks import Callback
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
import numpy as np
import tqdm
import sys
from contextlib import redirect_stdout
from main_wo_distortion import load_images
from cross_val_config import image_size
from evaluation import save_evaluation

seed = 2026
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

batch_size = 64
epochs = 200
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, test_loader, class_names = load_images(
    folder="images",
    image_size=image_size,
    batch_size=batch_size,
)

model = CNN(
    channels=(32, 64, 128),
    kernel_size=3,
    hidden_features=128,
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0,
)

results_path = Path(__file__).resolve().parent.parent / "results" / "best_model_results.txt"
results_path.parent.mkdir(parents=True, exist_ok=True)
checkpoint_path = results_path.parent / "best_model_best_train_loss.pt"
history_start = "=== BEST_MODEL_HISTORY ==="
history_end = "=== END_BEST_MODEL_HISTORY ==="


def evaluate(data_loader):
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


best_train_loss = float("inf")
best_epoch = 0

with results_path.open("a", encoding="utf-8") as history_file:
    history_file.write(
        f"\n{history_start}\n"
        f"Seed,{seed}\n"
        f"Image size,{image_size}\n"
        f"Batch size,{batch_size}\n"
        f"Epochs,{epochs}\n"
        "Epoch,TrainLoss,TrainAccuracy,TestLoss,TestAccuracy\n"
    )
    history_file.flush()

    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        model.eval()
        train_loss, train_accuracy = evaluate(train_loader)
        test_loss, test_accuracy = evaluate(test_loader)

        if train_loss < best_train_loss:
            best_train_loss = train_loss
            best_epoch = epoch
            torch.save(
                {
                    name: tensor.detach().cpu()
                    for name, tensor in model.state_dict().items()
                },
                checkpoint_path,
            )

        epoch_line = (
            f"Epoch {epoch}/{epochs} | "
            f"Train loss: {train_loss:.4f}, Train accuracy: {train_accuracy:.2%} | "
            f"Test loss: {test_loss:.4f}, Test accuracy: {test_accuracy:.2%}"
        )
        if best_epoch == epoch:
            epoch_line += " | saved best training-loss model"
        print(epoch_line, flush=True)
        history_file.write(
            f"{epoch},{train_loss:.17g},{train_accuracy:.17g},"
            f"{test_loss:.17g},{test_accuracy:.17g}\n"
        )
        history_file.flush()

    history_file.write(f"{history_end}\n")

model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model.eval()
best_test_loss, _ = evaluate(test_loader)
actual = []
predicted = []

with torch.no_grad():
    for images, labels in test_loader:
        predictions = model(images.to(device)).argmax(dim=1)
        actual.extend(labels.tolist())
        predicted.extend(predictions.cpu().tolist())

class_ids = list(range(len(class_names)))
accuracy = accuracy_score(actual, predicted)

metrics = {
    "Accuracy": accuracy,
    "Precision": precision_score(actual, predicted, average="macro", zero_division=0),
    "Sensitivity_recall": recall_score(actual, predicted, average="macro", zero_division=0),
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

with results_path.open("a", encoding="utf-8") as file, redirect_stdout(file):
    print("\n=== FINAL RESULTS FROM BEST TRAINING-LOSS CHECKPOINT ===")
    print(f"Seed: {seed}")
    print(f"Best epoch by training loss: {best_epoch}")
    print(f"Best training loss: {best_train_loss:.8f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Image size: {image_size}, batch size: {batch_size}, epochs: {epochs}")
    print(f"\nTest loss: {best_test_loss:.8f}")
    print(f"Test accuracy: {accuracy:.2%}\n")
    print(metrics)
    print("\nPer-class classification report (recall is sensitivity):")
    print(report)
    print("Confusion Matrix (rows = actual, columns = predicted):")
    print("Actual \\ Predicted\t" + "\t".join(class_names))
    for class_name, row in zip(class_names, matrix):
        print(class_name + "\t" + "\t".join(map(str, row)))

print(f"Test-Accuracy from best checkpoint: {accuracy:.2%}")
print(f"Best checkpoint saved at: {checkpoint_path}")
print(f"Vollständiger Bericht: {results_path}")