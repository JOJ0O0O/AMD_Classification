import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.model_selection import StratifiedKFold

from torchvision import datasets, transforms
from sklearn.model_selection import StratifiedKFold

'''
AI Declaration: Usage level 1: We used AI here to fix the problem that the images were not safed in a combined folder
since the created folder used to contain all images. AI rearranged a short snipped (line 53-57) and (line 100-108)
to remove duplicats. 
Furthmore, we used AI to include the structure below line 181. 
Used Model: ChatGPT G with high reasoning
Last use: 29.11.26 23:36h
'''

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data" / "images"

#set the resolution
IMAGE_SIZE = (128, 128)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)




# converting images to RGB vectors to give them an unique fingerprint
def pixel_hash(image):
    #use the actual RGB pixels so images with the same content are recognized, even if they from different folders
    pixels = np.asarray(image.convert("RGB"))
    digest = hashlib.sha256()
    digest.update(np.asarray(pixels.shape, dtype="<i8").tobytes())
    digest.update(pixels.tobytes())
    return digest.digest()


#combines the original train and validation folders into one folder containing every images only once using pixel values
def create_combined_folder():
    combined_folder = DATA_DIR / "combined"
    train_folder = DATA_DIR / "train"
    valid_folder = DATA_DIR / "valid"

    train_dataset = datasets.ImageFolder(train_folder)
    valid_dataset = datasets.ImageFolder(valid_folder)
    class_names = train_dataset.classes

    if len(class_names) != 4:
        raise ValueError(f"Expected 4 classes, got {class_names}")
    if class_names != valid_dataset.classes:
        raise ValueError("Training and validation splits contain different class names")

    seen = {}
    counts = dict.fromkeys(class_names, 0)
    duplicates = dict.fromkeys(class_names, 0)

    #build the new combined folder before replacing the previous one.
    with TemporaryDirectory(prefix=".combined_", dir=DATA_DIR) as temp:
        staging = Path(temp) / "combined"
        for name in class_names:
            (staging / name).mkdir(parents=True)

        for split, dataset in [("train", train_dataset), ("valid", valid_dataset)]:
            for path, label in dataset.samples:
                image_path = Path(path)
                class_name = class_names[label]

                with dataset.loader(str(image_path)) as image:
                    key = pixel_hash(image)

                if key in seen:
                    #repeated imagse only kept once, but differing labels are a data error
                    previous_label, previous_path = seen[key]
                    if previous_label != label:
                        raise ValueError(
                            f"Identical images have different class labels: "
                            f"{previous_path} and {image_path}"
                        )
                    duplicates[class_name] += 1
                    continue

                seen[key] = (label, image_path)
                relative_path = image_path.relative_to(DATA_DIR / split / class_name)
                destination = staging / class_name / relative_path
                destination.parent.mkdir(parents=True, exist_ok=True)

                #also the other way arround, keep different images even if they had the same file name
                original_destination = destination
                counter = 1
                while destination.exists():
                    destination = original_destination.with_name(
                        f"{original_destination.stem}__{split}_{counter}"
                        f"{original_destination.suffix}"
                    )
                    counter += 1

                shutil.copy2(image_path, destination)
                counts[class_name] += 1

        if any(count < 5 for count in counts.values()):
            raise ValueError(
                f"Each class must contain at least five unique images: {counts}"
            )

        backup = Path(temp) / "previous_combined"
        if combined_folder.exists():
            combined_folder.rename(backup)
        try:
            staging.rename(combined_folder)
        except Exception:
            if backup.exists():
                backup.rename(combined_folder)
            raise

    print("Combined path:", combined_folder.resolve())
    for name in class_names:
        print(f"{name}: {counts[name]} unique images, "
              f"{duplicates[name]} duplicates excluded")
    print("Total duplicates excluded:", sum(duplicates.values()))
    return combined_folder


#image preprocessing from pytorch
#images are resized and cropped to 128 x 128, converted to tensor & normalized with ImageNet values
def image_transform():
    return transforms.Compose([
        transforms.Resize(max(IMAGE_SIZE)),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


#loads cleaned dataset and creates the fixed train/validation split
def load_dataset():
    #start from all unique images, so the final split does not contain duplicates
    combined_folder = create_combined_folder()
    dataset = datasets.ImageFolder(combined_folder, transform=image_transform())
    class_names = dataset.classes

    targets = np.asarray(dataset.targets)
    class_counts = np.bincount(targets, minlength=len(class_names))
    if np.any(class_counts < 5):
        raise ValueError("Each class must contain at least five images to split")

    #keeping class proportions balanced and make the split reproducible
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    train_indices, valid_indices = next(
        splitter.split(np.zeros(len(targets)), targets)
    )

    X_train, y_train = load_images(dataset, class_names, train_indices)
    X_valid, y_valid = load_images(dataset, class_names, valid_indices)

    for split, labels in [("train", y_train), ("valid", y_valid)]:
        print(f"\n{split}: {len(labels)} images")
        for label, name in enumerate(class_names):
            print(f"{name}: {np.count_nonzero(labels == label)}")

    return X_train, y_train, X_valid, y_valid, class_names


#if indices are provided, only those images are loaded, otherwise, the entire dataset is returned
def load_images(folder, class_names, indices=None):
    if isinstance(folder, datasets.ImageFolder):
        dataset = folder
    else:
        dataset = datasets.ImageFolder(folder, transform=image_transform())

    if dataset.classes != list(class_names):
        raise ValueError(f"Unexpected class names: {dataset.classes}")

    if indices is None:
        indices = np.arange(len(dataset))

    X = np.empty((len(indices), 3 * IMAGE_SIZE[0] * IMAGE_SIZE[1]),
                 dtype=np.float32)
    y = np.empty(len(indices), dtype=np.int64)

    #flatten RGB images into vectors for the random forest and decision tree
    for i, index in enumerate(indices):
        image, label = dataset[int(index)]
        X[i] = image.permute(1, 2, 0).numpy().reshape(-1)
        y[i] = label

    return X, y


if __name__ == "__main__":
    X_train, y_train, X_valid, y_valid, class_names = load_dataset()

    print("Classes:", class_names)
    print("Training:", X_train.shape)
    print("Validation:", X_valid.shape)
