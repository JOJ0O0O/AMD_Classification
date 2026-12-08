import argparse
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
    confusion_matrix,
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

model.train()
for epoch in range(1, epochs + 1):
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()

        model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            predictions = model(images.to(device)).argmax(dim=1)
            correct += (predictions == labels.to(device)).sum().item()
            total += labels.size(0)

    model.train()

    if epoch == 1:
        accuracy_path = Path(__file__).resolve().parent.parent / "results" / "test_accuracy_per_epoch.csv"
        accuracy_path.parent.mkdir(parents=True, exist_ok=True)
        accuracy_path.write_text("Epoche,Test_Accuracy\n", encoding="utf-8")

    with accuracy_path.open("a", encoding="utf-8") as file:
        file.write(f"{epoch},{correct / total:.6f}\n")
    print(f"Epoch {epoch}/{epochs} completed", flush=True)

model.eval()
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
matrix = confusion_matrix(actual, predicted, labels=class_ids)

results_path = Path(__file__).resolve().parent.parent / "results" / "best_model_results.txt"
results_path.parent.mkdir(exist_ok=True)

with results_path.open("a", encoding="utf-8") as file, redirect_stdout(file):
    print("\nModel: cnn")
    print(f"Image size: {image_size}, batch size: {batch_size}, epochs: {epochs}")
    print(f"\nTest accuracy: {accuracy:.2%}\n")
    print(metrics)
    print("\nPer-class classification report (recall is sensitivity):")
    print(report)
    print("Confusion Matrix (rows = actual, columns = predicted):")
    print("Actual \\ Predicted\t" + "\t".join(class_names))
    for class_name, row in zip(class_names, matrix):
        print(class_name + "\t" + "\t".join(map(str, row)))

print(f"Test-Accuracy: {accuracy:.2%}")
print(f"Full report can be found at: {results_path}")