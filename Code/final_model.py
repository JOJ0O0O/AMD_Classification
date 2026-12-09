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
# Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from main_wo_distortion import IMAGENET_MEAN, IMAGENET_STD, load_images
# END GRAD-CAM CHANGES
# Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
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
# Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
def compute_grad_cam(model, images, target_layer):
    # CALIBRATION CHANGE: Include confidence in the validation batch outputs.
    # Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
    """Return the predicted class, Grad-CAM heatmap and confidence per image.

    Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
    """
    captured_features = []

    def capture_features(_module, _inputs, output):
        captured_features.append(output)

    with target_layer.register_forward_hook(capture_features):
        logits = model(images)
    features, = captured_features
    predictions = logits.argmax(dim=1)

    # In eval mode, each score depends only on its own image.
    # Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
    target_scores = logits.gather(1, predictions.unsqueeze(1))
    gradients, = torch.autograd.grad(target_scores.sum(), features)
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heatmaps = (weights * features.detach()).sum(dim=1, keepdim=True).relu()
    heatmaps = F.interpolate(
        heatmaps, size=images.shape[-2:], mode="bilinear", align_corners=False
    ).squeeze(1)

    # Scale each image independently and keep all-zero maps at zero.
    # Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
    heatmaps = heatmaps - heatmaps.amin(dim=(1, 2), keepdim=True)
    peaks = heatmaps.amax(dim=(1, 2), keepdim=True)
    heatmaps = heatmaps / peaks.clamp_min(torch.finfo(heatmaps.dtype).tiny)
    # BEGIN CALIBRATION CHANGES: Reuse the logits from the Grad-CAM forward pass.
    # Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
    confidences = logits.detach().softmax(dim=1).amax(dim=1)
    return predictions.cpu(), heatmaps.cpu(), confidences.cpu()
    # END CALIBRATION CHANGES
    # Codex change | Date: 2026-12-09 | Access method: VS Code Plugin


def save_grad_cam_color_scale(output_path, colormap, scale):
    """Save a single legend for the activation colours used in all overlays.

    Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
    """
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
# Codex change | Date: 2026-12-09 | Access method: VS Code Plugin


# BEGIN CALIBRATION CHANGES: Summarise calibration and plot each predicted class.
# Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
def compute_calibration(actual, predicted, confidences, *, min_bin_size=40, max_bins=10):
    """Return per-bin counts, mean confidences and accuracies, plus weighted ECE.

    Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
    """
    confidence = np.asarray(confidences, dtype=float)
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    if (
        confidence.ndim != 1
        or actual.shape != confidence.shape
        or predicted.shape != confidence.shape
    ):
        raise ValueError("Calibration requires matching one-dimensional validation data.")
    sample_count = confidence.size
    if sample_count == 0:
        return [], None
    correct = actual == predicted

    # Adapt the number of bins to the sample count and the requested minimum bin size.
    # Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
    target_bin_count = max(1, min(max_bins, sample_count // min_bin_size))
    order = np.argsort(confidence)
    sorted_confidence = confidence[order]
    target_cuts = np.arange(1, target_bin_count) * sample_count // target_bin_count

    # Keep identical scores together and merge any resulting undersized bins.
    # Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
    candidate_cuts = np.searchsorted(
        sorted_confidence, sorted_confidence[target_cuts - 1], side="right"
    )
    cuts = []
    previous_cut = 0
    for cut in candidate_cuts:
        if cut - previous_cut >= min_bin_size and sample_count - cut >= min_bin_size:
            cuts.append(cut)
            previous_cut = cut

    bins = []
    weighted_gap = 0.0
    for indices in np.split(order, cuts):
        count = len(indices)
        mean_confidence = confidence[indices].mean()
        accuracy = correct[indices].mean()
        bins.append((count, mean_confidence, accuracy))
        weighted_gap += count * abs(accuracy - mean_confidence)
    return bins, weighted_gap / sample_count


def save_reliability_diagram(bins, ece, output_path, *, class_name):
    """Plot observed accuracy against mean confidence for one predicted class.

    Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
    """
    mean_confidences = [mean_confidence for _, mean_confidence, _ in bins]
    accuracies = [accuracy for _, _, accuracy in bins]
    ece_label = "N/A" if ece is None else f"{ece:.2%}"
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.plot(
        [0, 1], [0, 1],
        linestyle="--", color="0.5", label="Perfect calibration",
    )
    axis.plot(
        mean_confidences, accuracies,
        marker="o", color="#315298", clip_on=False,
        label=f"Validation bins (ECE = {ece_label})",
    )
    if not bins:
        axis.text(
            0.5, 0.25, "No validation predictions for this class",
            ha="center", transform=axis.transAxes,
        )
    axis.set(
        title=f"Reliability diagram for {class_name} predictions",
        xlabel="Mean confidence per bin",
        ylabel="Observed accuracy",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.set_aspect("equal")
    axis.grid(alpha=0.2)
    axis.legend(loc="upper left")
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
# END CALIBRATION CHANGES
# Codex change | Date: 2026-12-09 | Access method: VS Code Plugin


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
confidences = []  # CALIBRATION CHANGE: Collect one confidence per validation image.
# Codex change | Date: 2026-12-09 | Access method: VS Code Plugin

# BEGIN GRAD-CAM CHANGES: Explain every validation prediction in one pass.
# Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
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
        # BEGIN CALIBRATION CHANGES: Collect confidence alongside the predicted labels.
        # Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
        predictions, heatmaps, batch_confidences = compute_grad_cam(
            model, images.to(device), target_layer
        )
        confidences.extend(batch_confidences.tolist())
        # END CALIBRATION CHANGES
        # Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
        batch_actual = labels.tolist()
        batch_predicted = predictions.tolist()

        # Undo the loader's normalisation before blending the heatmap with the image.
        # Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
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
# Codex change | Date: 2026-12-09 | Access method: VS Code Plugin

# BEGIN CALIBRATION CHANGES: Compute pooled and class-specific calibration from validation.
# Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
actual_labels = np.asarray(actual)
predicted_labels = np.asarray(predicted)
prediction_confidences = np.asarray(confidences)
pooled_bins, pooled_ece = compute_calibration(
    actual_labels, predicted_labels, prediction_confidences
)
calibration_results = [("All validation predictions", pooled_bins, pooled_ece, None)]
class_min_bin_size = 20
class_max_bins = 5

for class_id, class_name in enumerate(class_names):
    class_mask = predicted_labels == class_id
    class_bins, class_ece = compute_calibration(
        actual_labels[class_mask],
        predicted_labels[class_mask],
        prediction_confidences[class_mask],
        min_bin_size=class_min_bin_size,
        max_bins=class_max_bins,
    )
    reliability_path = results_path.parent / f"final_model_reliability_diagram_{class_name}.png"
    save_reliability_diagram(class_bins, class_ece, reliability_path, class_name=class_name)
    calibration_results.append(
        (f"Predicted class {class_name}", class_bins, class_ece, reliability_path)
    )
# END CALIBRATION CHANGES
# Codex change | Date: 2026-12-09 | Access method: VS Code Plugin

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

    # BEGIN CALIBRATION CHANGES: Report pooled and class-specific bin statistics and ECE.
    # Codex change | Date: 2026-12-09 | Access method: VS Code Plugin
    print("\n=== VALIDATION CALIBRATION ===")
    print(
        f"Class diagrams use up to {class_max_bins} adaptive bins, "
        f"with at least {class_min_bin_size} predictions per bin when possible."
    )
    for name, bins, ece, diagram_path in calibration_results:
        sample_count = sum(count for count, _, _ in bins)
        ece_label = "N/A" if ece is None else f"{ece:.2%}"
        print(f"\n{name}")
        print(f"Validation images: {sample_count}, confidence bins: {len(bins)}")
        print(f"Expected Calibration Error (ECE): {ece_label}")
        if bins:
            print("Bin\tImages\tMean confidence\tObserved accuracy\tAccuracy minus confidence (pp)")
            for bin_index, (count, mean_confidence, observed_accuracy) in enumerate(bins, 1):
                gap = 100 * (observed_accuracy - mean_confidence)
                print(
                    f"{bin_index}\t{count}\t{mean_confidence:.2%}\t"
                    f"{observed_accuracy:.2%}\t{gap:+.2f}"
                )
        if diagram_path is not None:
            print(f"Reliability diagram: {diagram_path.name}")
    # END CALIBRATION CHANGES
    # Codex change | Date: 2026-12-09 | Access method: VS Code Plugin

print(f"Test-Accuracy from best checkpoint: {accuracy:.2%}")
print(f"Vollständiger Bericht: {results_path}")
