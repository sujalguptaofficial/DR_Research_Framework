import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm


# CLAHE parameters
DEFAULT_CLIP_LIMIT = 2.0
DEFAULT_TILE_GRID_SIZE = (8, 8)


def clahe(
    image: np.ndarray,
    clip_limit: float = DEFAULT_CLIP_LIMIT,
    tile_grid_size: tuple = DEFAULT_TILE_GRID_SIZE,
) -> np.ndarray:
    """
    Apply CLAHE preprocessing to retinal fundus image.

    CLAHE improves local contrast while limiting noise amplification.

    Parameters
    ----------
    image : np.ndarray
        Input BGR retinal image.

    clip_limit : float
        Contrast limiting parameter.

    tile_grid_size : tuple
        Size of contextual regions.

    Returns
    -------
    np.ndarray
        CLAHE enhanced BGR image.
    """

    if image is None or image.size == 0:
        return image


    # Convert BGR to LAB color space
    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB,
    )


    # Split LAB channels
    l_channel, a_channel, b_channel = cv2.split(lab)


    # Apply CLAHE only on L channel
    clahe_operator = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    )


    enhanced_l = clahe_operator.apply(
        l_channel
    )


    # Merge channels back
    enhanced_lab = cv2.merge(
        [
            enhanced_l,
            a_channel,
            b_channel,
        ]
    )


    # Convert LAB back to BGR
    enhanced = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR,
    )


    return enhanced



def clahe_dataset(
    input_dir: Path,
    output_dir: Path,
) -> None:
    """
    Apply CLAHE to complete image dataset.

    Parameters
    ----------
    input_dir : Path
        Folder containing Ben Graham images.

    output_dir : Path
        Folder where CLAHE images will be saved.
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
        f"\nCLAHE preprocessing ({len(image_files)} images)..."
    )


    for image_path in tqdm(
        image_files,
        desc="CLAHE",
    ):

        image = cv2.imread(
            str(image_path)
        )


        if image is None:
            continue


        enhanced = clahe(
            image
        )


        cv2.imwrite(
            str(output_dir / image_path.name),
            enhanced,
        )


    print(
        "CLAHE preprocessing completed."
    )


__all__ = [
    "clahe",
    "clahe_dataset",
]