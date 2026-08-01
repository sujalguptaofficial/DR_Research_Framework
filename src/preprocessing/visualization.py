from pathlib import Path

import cv2
import matplotlib.pyplot as plt


def create_preprocessing_visualization(
    raw_path: Path,
    border_crop_path: Path,
    ben_graham_path: Path,
    clahe_path: Path,
    resize_path: Path,
    output_dir: Path,
    image_name: str = None,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    # Select first image if no image specified

    if image_name is None:

        image_name = sorted(
            raw_path.glob("*.png")
        )[0].name



    paths = [

        ("Original",
         raw_path / image_name),

        ("Border Crop",
         border_crop_path / image_name),

        ("Ben Graham",
         ben_graham_path / image_name),

        ("CLAHE",
         clahe_path / image_name),

        ("Resize 224×224",
         resize_path / image_name),

    ]



    images = []

    titles = []


    for title, path in paths:

        image = cv2.imread(
            str(path)
        )

        if image is None:
            continue


        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )


        images.append(image)

        titles.append(title)



    plt.figure(
        figsize=(18,5)
    )


    for i, image in enumerate(images):

        plt.subplot(
            1,
            len(images),
            i + 1
        )

        plt.imshow(image)

        plt.title(
            titles[i]
        )

        plt.axis("off")



    plt.tight_layout()


    output_file = (
        output_dir /
        "preprocessing_comparison.png"
    )


    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )


    plt.close()


    print(
        f"Visualization saved: {output_file}"
    )



__all__ = [
    "create_preprocessing_visualization"
]