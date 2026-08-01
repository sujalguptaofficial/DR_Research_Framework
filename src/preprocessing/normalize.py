from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# ImageNet normalization values
IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)



def imagenet_normalize(
    image: np.ndarray,
) -> np.ndarray:
    """
    Apply ImageNet normalization.

    Steps:
    1. Convert BGR to RGB
    2. Scale pixel values to 0-1
    3. Apply ImageNet mean/std normalization

    Returns:
        Normalized float32 image
    """

    if image is None or image.size == 0:
        return image


    # OpenCV loads BGR, convert to RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )


    # Convert uint8 -> float
    image = image.astype(
        np.float32
    ) / 255.0


    # Normalize
    image = (
        image - IMAGENET_MEAN
    ) / IMAGENET_STD


    return image.astype(
        np.float32
    )



def normalize_dataset(
    input_dir: Path,
    output_dir: Path,
) -> None:
    """
    Apply ImageNet normalization to resized images.

    Saves:
        .npy files
    """


    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    image_files = sorted(
        input_dir.glob("*.png")
    )


    if len(image_files) == 0:
        print("No images found.")
        return


    print(
        f"\nImageNet normalization ({len(image_files)} images)..."
    )


    for image_path in tqdm(
        image_files,
        desc="Normalize",
    ):

        image = cv2.imread(
            str(image_path)
        )


        if image is None:
            continue


        normalized = imagenet_normalize(
            image
        )


        save_path = (
            output_dir /
            image_path.stem
        )


        np.save(
            str(save_path),
            normalized,
        )


    print(
        "ImageNet normalization completed."
    )


__all__ = [
    "imagenet_normalize",
    "normalize_dataset",
]