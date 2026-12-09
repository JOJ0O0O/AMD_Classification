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
# BEGIN GRAD-CAM CHANGES: Imports for the overlays and the shared colour scale.
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from main_wo_distortion import IMAGENET_MEAN, IMAGENET_STD, load_images
# END GRAD-CAM CHANGES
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
epochs = 10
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

results_path = Path(__file__).resolve().parent.parent / "results" / "final_model_results.txt"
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


# BEGIN GRAD-CAM CHANGES: Compute the heatmaps and render the colour scale.
def compute_grad_cam(model, images, target_layer):
    """Return the predicted class and its Grad-CAM heatmap for each image."""
    captured_features = []

    def capture_features(_module, _inputs, output):
        captured_features.append(output)

    with target_layer.register_forward_hook(capture_features):
        logits = model(images)
    features, = captured_features
    predictions = logits.argmax(dim=1)

    # In eval mode, each score depends only on its own image.
    target_scores = logits.gather(1, predictions.unsqueeze(1))
    gradients, = torch.autograd.grad(target_scores.sum(), features)
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heatmaps = (weights * features.detach()).sum(dim=1, keepdim=True).relu()
    heatmaps = F.interpolate(
        heatmaps, size=images.shape[-2:], mode="bilinear", align_corners=False
    ).squeeze(1)

    # Scale each image independently and keep all-zero maps at zero.
    heatmaps = heatmaps - heatmaps.amin(dim=(1, 2), keepdim=True)
    peaks = heatmaps.amax(dim=(1, 2), keepdim=True)
    heatmaps = heatmaps / peaks.clamp_min(torch.finfo(heatmaps.dtype).tiny)
    return predictions.cpu(), heatmaps.cpu()


def save_grad_cam_color_scale(output_path, colormap, scale):
    """Save a single legend for the activation colours used in all overlays."""
    figure, axis = plt.subplots(figsize=(7, 1.3))
    figure.colorbar(
        ScalarMappable(norm=scale, cmap=colormap),
        cax=axis,
        orientation="horizontal",
        ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
        label="Grad-CAM activation per image (0 = low, 1 = high)",
    )
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
# END GRAD-CAM CHANGES


best_train_loss = float("inf")
best_epoch = 0

for epoch in range(1, epochs + 1):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()

model.eval()
actual = []
predicted = []

# BEGIN GRAD-CAM CHANGES: Explain every validation prediction in one pass.
grad_cam_path = results_path.parent / "Grad-CAM_images"
for class_name in class_names:
    (grad_cam_path / class_name).mkdir(parents=True, exist_ok=True)

grad_cam_colormap = plt.get_cmap("turbo")
grad_cam_scale = Normalize(vmin=0, vmax=1)
target_layer = next(
    layer for layer in reversed(model.features) if isinstance(layer, nn.Conv2d)
)
image_mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
image_std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

with torch.enable_grad():
    for images, labels in test_loader:
        predictions, heatmaps = compute_grad_cam(model, images.to(device), target_layer)
        batch_actual = labels.tolist()
        batch_predicted = predictions.tolist()

        # Undo the loader's normalisation before blending the heatmap with the image.
        rgb_images = (images * image_std + image_mean).clamp(0, 1)
        rgb_images = rgb_images.permute(0, 2, 3, 1).numpy()
        for image_number, (image, heatmap, actual_id, predicted_id) in enumerate(
            zip(rgb_images, heatmaps.numpy(), batch_actual, batch_predicted, strict=True),
            start=len(actual) + 1,
        ):
            actual_class = class_names[actual_id]
            predicted_class = class_names[predicted_id]
            filename = f"pred_{predicted_class}_{image_number:04d}_act_{actual_class}.png"
            heatmap_rgb = grad_cam_colormap(grad_cam_scale(heatmap))[..., :3]
            overlay = np.clip(0.6 * image + 0.4 * heatmap_rgb, 0, 1)
            plt.imsave(grad_cam_path / actual_class / filename, overlay)

        actual.extend(batch_actual)
        predicted.extend(batch_predicted)

save_grad_cam_color_scale(
    grad_cam_path / "color_scale.png", grad_cam_colormap, grad_cam_scale
)
# END GRAD-CAM CHANGES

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
    results_path.parent / "final_model",
)

with results_path.open("w", encoding="utf-8") as file, redirect_stdout(file):
    print("\n=== FINAL RESULTS FROM BEST TRAINING-LOSS CHECKPOINT ===")
    print(f"Seed: {seed}")
    print(f"Image size: {image_size}, batch size: {batch_size}, epochs: {epochs}")
    print(f"Test accuracy: {accuracy:.2%}\n")
    print(metrics)
    print("\nPer-class classification report (recall is sensitivity):")
    print(report)
    print("Confusion Matrix (rows = actual, columns = predicted):")
    print("Actual \\ Predicted\t" + "\t".join(class_names))
    for class_name, row in zip(class_names, matrix):
        print(class_name + "\t" + "\t".join(map(str, row)))

print(f"Test-Accuracy from best checkpoint: {accuracy:.2%}")
print(f"Vollständiger Bericht: {results_path}")
