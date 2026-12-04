import hashlib
from collections import Counter
import numpy as np 
import matplotlib.pyplot as plt 
import pandas as pd 
#import pillow 
import joblib
from pathlib import Path 
from PIL import Image

#step one: load the data
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data" / "images"

IMAGE_SIZE = (256, 256)

def load_dataset():
    #detect class names automatically from training folders
    class_names = sorted(
    folder.name
        for folder in (DATA_DIR / "train").iterdir()
        if folder.is_dir()
    )

    if len(class_names) != 4:
            raise ValueError(f"Expected 4 classes, got {class_names}")
    
    #load training and validation images
    X_train, y_train = load_images(DATA_DIR / "train", class_names)
    X_valid, y_valid = load_images(DATA_DIR / "valid", class_names)

    print("Training path:", (DATA_DIR / "train").resolve())
    print("Validation path:", (DATA_DIR / "valid").resolve())

    for split in ["train", "valid"]:
        print(f"\n{split}:")

        for name in class_names:
            folder = DATA_DIR / split / name

            image_files = [
                f for f in folder.glob("*")
                if f.is_file()
                and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]

            print(f"{name}: {len(image_files)}")

    return X_train, y_train, X_valid, y_valid, class_names

#convert to actual pixel values and convert them into vectors 
def load_images(folder, class_names):
    X = []  # Image features (numbers)
    y = []  # Correct labels (0, 1, 2, 3)

    for label, class_name in enumerate(class_names):
        class_folder = folder / class_name

        for image_path in sorted(class_folder.glob("*")):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            with Image.open(image_path) as image:
                image = image.convert("RGB")          #3 color channels
                image = image.resize(IMAGE_SIZE)      #128 x 128
                array = np.asarray(image)             #pixels -> numbers
                array = array.astype(np.float32) / 255.0
                features = array.flatten()            #128x128x3

                X.append(features)
                y.append(label)

    return np.array(X), np.array(y)

def check_duplicates(X_train, X_valid):
    # Generate a hash for each image vector
    train_hashes = [
        hashlib.sha256(vector.tobytes()).digest()
        for vector in X_train
    ]

    valid_hashes = [
        hashlib.sha256(vector.tobytes()).digest()
        for vector in X_valid
    ]

    # Count occurrences of each unique image vector
    train_counts = Counter(train_hashes)
    valid_counts = Counter(valid_hashes)

    # Find identical vectors across training and validation
    shared = train_counts.keys() & valid_counts.keys()

    train_matches = sum(train_counts[h] for h in shared)
    valid_matches = sum(valid_counts[h] for h in shared)

    # Find duplicates within each dataset
    train_duplicates = len(X_train) - len(train_counts)
    valid_duplicates = len(X_valid) - len(valid_counts)

    print("\n========== DUPLICATE IMAGE CHECK ==========")

    print(f"Total training images: {len(X_train)}")
    print(f"Total validation images: {len(X_valid)}")

    print("\nDuplicates within datasets:")
    print(f"Duplicates within training: {train_duplicates}")
    print(f"Duplicates within validation: {valid_duplicates}")

    print("\nOverlap between training and validation:")
    print(f"Unique shared image vectors: {len(shared)}")
    print(f"Training images also in validation: {train_matches}")
    print(f"Validation images also in training: {valid_matches}")

    if len(X_valid) > 0:
        percentage = 100 * valid_matches / len(X_valid)
        print(f"Validation data leakage: {percentage:.2f}%")

    print("===========================================")

if __name__ == "__main__":
    X_train, y_train, X_valid, y_valid, class_names = load_dataset()

    print("Classes:", class_names)
    print("Training:", X_train.shape)
    print("Validation:", X_valid.shape)

    check_duplicates(X_train, X_valid)