
import os

dataset_path = "dataset"

image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

total_images = 0

print("MANGO DISEASE DATASET REPORT")
print("-" * 40)

for root, dirs, files in os.walk(dataset_path):

    images = [
        file for file in files
        if file.lower().endswith(image_extensions)
    ]

    if images:
        class_name = os.path.basename(root)

        image_count = len(images)

        total_images += image_count

        print(f"{class_name}: {image_count} images")

print("-" * 40)
print(f"Total images: {total_images}")
