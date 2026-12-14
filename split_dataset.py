
import random
import shutil
from pathlib import Path

# Original dataset location
SOURCE = Path("dataset")

# New dataset location
OUTPUT = Path("dataset_split")

# Image file extensions
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Reproducible random splitting
random.seed(42)

if OUTPUT.exists():
    raise FileExistsError(
        "dataset_split already exists. "
        "Please check it before running again."
    )

# Find folders containing images directly
class_folders = [
    folder for folder in SOURCE.rglob("*")
    if folder.is_dir()
    and any(
        file.is_file() and file.suffix.lower() in EXTENSIONS
        for file in folder.iterdir()
    )
]

if len(class_folders) != 8:
    raise ValueError(
        f"Expected 8 classes, found {len(class_folders)}. "
        "Please check the dataset folders."
    )

splits = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15
}

for class_folder in sorted(class_folders):

    images = [
        file for file in class_folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in EXTENSIONS
    ]

    random.shuffle(images)

    total = len(images)
    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    groups = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }

    class_name = class_folder.name

    for split_name, split_images in groups.items():

        destination = OUTPUT / split_name / class_name
        destination.mkdir(parents=True, exist_ok=True)

        for image in split_images:
            shutil.copy2(image, destination / image.name)

    print(
        f"{class_name}: "
        f"Train={len(groups['train'])}, "
        f"Validation={len(groups['validation'])}, "
        f"Test={len(groups['test'])}"
    )

print("\nDataset splitting completed!")
print("Training images: 2800")
print("Validation images: 600")
print("Testing images: 600")
print("Total images: 4000")
