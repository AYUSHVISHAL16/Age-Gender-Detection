import os
import cv2
import numpy as np


def load_dataset(dataset_path, img_size=128):
    """
    Load UTKFace Dataset

    Parameters:
        dataset_path : Path to UTKFace dataset
        img_size     : Image size (default = 128)

    Returns:
        images  : Face Images
        ages    : Age Labels
        genders : Gender Labels
    """

    images = []
    ages = []
    genders = []

    for filename in os.listdir(dataset_path):

        # Skip non-image files
        if not filename.endswith(".jpg"):
            continue

        try:
            # Filename format:
            # age_gender_race_date.jpg.chip.jpg

            parts = filename.split("_")

            age = int(parts[0])
            gender = int(parts[1])

            image_path = os.path.join(dataset_path, filename)

            image = cv2.imread(image_path)

            if image is None:
                continue

            # Resize image
            image = cv2.resize(image, (img_size, img_size))

            # Normalize pixel values
            image = image.astype(np.float32) / 255.0

            images.append(image)

            # Version 1 stores actual age
            ages.append(age)

            genders.append(gender)

        except Exception:
            continue

    images = np.array(images, dtype=np.float32)
    ages = np.array(ages, dtype=np.float32)
    genders = np.array(genders, dtype=np.int32)

    print("\nDataset Loaded Successfully!")
    print("Total Images :", len(images))
    print("Images Shape :", images.shape)
    print("Ages Shape   :", ages.shape)
    print("Gender Shape :", genders.shape)

    return images, ages, genders