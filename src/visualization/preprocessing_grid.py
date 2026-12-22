"""
==============================================================================
Publication-quality preprocessing comparison grid

Creates

outputs/
    EXP03/
        visualization/
            preprocessing_grid.png
            preprocessing_grid.pdf
            preprocessing_grid.svg

Author: Sujal Gupta
==============================================================================
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.visualization.style import (
    save_figure,
    set_publication_style,
)

from src.visualization.utils import (
    representative_image,
    get_visualization_dir,
)

##############################################################################
# Configuration
##############################################################################

STAGES = [

    ("Original", "original"),

    ("Border Crop", "border_crop"),

    ("Ben Graham", "ben_graham"),

    ("CLAHE", "clahe"),

    ("Resize", "resize"),

    ("Normalize", "normalize"),

]

##############################################################################
# Image Loading
##############################################################################

def load_rgb_image(image_path: Path):
    """
    Load RGB image.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    return image


def load_normalized_image(file_path: Path):
    """
    Convert normalized numpy image back to displayable RGB.
    """

    image = np.load(file_path)

    image = image.astype(np.float32)

    image -= image.min()

    if image.max() > 0:
        image /= image.max()

    image = (255 * image).astype(np.uint8)

    return image


def get_stage_image(project_root: Path, stage: str, filename: str):

    if stage == "original":

        path = (
            project_root
            / "dataset"
            / "raw"
            / "train_images"
            / filename
        )

        return load_rgb_image(path)

    elif stage == "normalize":

        path = (
            project_root
            / "outputs"
            / "EXP03"
            / "train"
            / "normalize"
            / filename.replace(".png", ".npy")
                      .replace(".jpg", ".npy")
                      .replace(".jpeg", ".npy")
        )

        return load_normalized_image(path)

    else:

        path = (
            project_root
            / "outputs"
            / "EXP03"
            / "train"
            / stage
            / filename
        )

        return load_rgb_image(path)


def load_images(project_root: Path):
    """
    Load one representative retinal image from every preprocessing stage.
    """

    representative = representative_image(project_root)

    filename = representative.name

    images = []

    for label, stage in STAGES:

        images.append(

            (
                label,
                get_stage_image(
                    project_root,
                    stage,
                    filename,
                ),
            )

        )

    return images

##############################################################################
# Create Figure
##############################################################################

def create_preprocessing_grid(project_root: Path):
    """
    Create a publication-quality preprocessing comparison grid.
    """

    set_publication_style()

    images = load_images(project_root)

    fig, axes = plt.subplots(
        1,
        len(images),
        figsize=(18, 4),
        dpi=600,
        constrained_layout=True,
    )

    fig.suptitle(
        "Comparison of Image Preprocessing Stages",
        fontsize=18,
        fontweight="bold",
    )

    for ax, (label, image) in zip(axes, images):

        ax.imshow(image)

        ax.set_title(
            label,
            fontsize=12,
            pad=10,
            fontweight="bold",
        )

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_linewidth(1.2)
            spine.set_edgecolor("black")

    return fig


##############################################################################
# Export
##############################################################################

def generate_preprocessing_grid(project_root: Path):

    output_dir = get_visualization_dir(project_root)

    fig = create_preprocessing_grid(project_root)

    save_figure(
        fig,
        output_dir / "preprocessing_grid.png",
        close=False,
    )

    fig.savefig(
        output_dir / "preprocessing_grid.pdf",
        dpi=600,
        bbox_inches="tight",
    )

    fig.savefig(
        output_dir / "preprocessing_grid.svg",
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)

    print()
    print("=" * 70)
    print("[OK] preprocessing_grid generated successfully")
    print(output_dir)
    print("=" * 70)


##############################################################################
# Main
##############################################################################

if __name__ == "__main__":

    generate_preprocessing_grid(PROJECT_ROOT)