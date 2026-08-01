import cv2
from pathlib import Path
from tqdm import tqdm


DEFAULT_SIZE = (224, 224)


def resize_image(
    image,
    size=DEFAULT_SIZE,
):
    """
    Resize retinal image for deep learning models.

    Parameters
    ----------
    image : np.ndarray
        Input image.

    size : tuple
        Target size.

    Returns
    -------
    np.ndarray
        Resized image.
    """

    if image is None or image.size == 0:
        return image

    resized = cv2.resize(
        image,
        size,
        interpolation=cv2.INTER_AREA,
    )

    return resized



def resize_dataset(
    input_dir: Path,
    output_dir: Path,
):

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
        f"\nResize preprocessing ({len(image_files)} images)..."
    )


    for image_path in tqdm(
        image_files,
        desc="Resize",
    ):

        image = cv2.imread(
            str(image_path)
        )


        if image is None:
            continue


        resized = resize_image(
            image
        )


        cv2.imwrite(
            str(output_dir / image_path.name),
            resized,
        )


    print(
        "Resize preprocessing completed."
    )


__all__ = [
    "resize_image",
    "resize_dataset",
]