from pathlib import Path

import cv2
from tqdm import tqdm


def crop_image_from_gray(image):
    """
    Remove black borders from a retinal fundus image.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    mask = gray > 7

    if mask.any():

        rows = mask.any(axis=1)
        cols = mask.any(axis=0)

        y_min, y_max = rows.argmax(), len(rows) - rows[::-1].argmax()
        x_min, x_max = cols.argmax(), len(cols) - cols[::-1].argmax()

        image = image[y_min:y_max, x_min:x_max]

    return image


def border_crop_dataset (dataset_path: Path, output_path: Path):

    input_dir = dataset_path

    output_dir = output_path

    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(input_dir.glob("*.png"))

    print(f"\nCropping {len(image_files)} images...")

    for image_path in tqdm(image_files, desc="Border Crop"):

        image = cv2.imread(str(image_path))
        if image is None:
         continue

        image = crop_image_from_gray(image)

        save_path = output_dir / image_path.name

        cv2.imwrite(str(save_path), image)

    print("Border crop completed.")