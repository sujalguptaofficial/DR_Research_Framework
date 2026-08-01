from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


DEFAULT_SIGMA = 30
DEFAULT_ALPHA = 4.0
DEFAULT_BETA = -4.0
DEFAULT_GAMMA = 128.0


def ben_graham(
    image: np.ndarray,
    sigma: int = DEFAULT_SIGMA,
) -> np.ndarray:
    """
    Apply Ben Graham preprocessing to a retinal fundus image.

    Formula:
        Output = 4 × Image − 4 × GaussianBlur(Image) + 128
    """

    if image is None or image.size == 0:
        return image

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
    )

    enhanced = cv2.addWeighted(
        image,
        DEFAULT_ALPHA,
        blurred,
        DEFAULT_BETA,
        DEFAULT_GAMMA,
    )

    enhanced = np.clip(
        enhanced,
        0,
        255,
    ).astype(np.uint8)

    return enhanced


def ben_graham_dataset(
    input_dir: Path,
    output_dir: Path,
) -> None:

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_files = sorted(input_dir.glob("*.png"))

    if len(image_files) == 0:
        print("No images found.")
        return

    print(f"\nBen Graham preprocessing ({len(image_files)} images)...")

    for image_path in tqdm(
        image_files,
        desc="Ben Graham",
    ):

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        enhanced = ben_graham(image)

        cv2.imwrite(
            str(output_dir / image_path.name),
            enhanced,
        )

    print("Ben Graham preprocessing completed.")


__all__ = [
    "ben_graham",
    "ben_graham_dataset",
]