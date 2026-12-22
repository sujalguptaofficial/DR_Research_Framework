"""
==============================================================================
Publication Quality Image Preprocessing Pipeline

Creates a workflow figure using REAL retinal images.

Output

outputs/
    EXP03/
        visualization/
            preprocessing_pipeline.png
            preprocessing_pipeline.pdf
            preprocessing_pipeline.svg

Author:
    Sujal Gupta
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

from matplotlib.patches import FancyArrowPatch

from src.visualization.style import save_figure
from src.visualization.style import set_publication_style
from src.visualization.utils import (
    representative_image,
    stage_image,
    get_visualization_dir,
)

###############################################################################
# Configuration
###############################################################################

STAGES = [

    ("Original", "original"),

    ("Border Crop", "border_crop"),

    ("Ben Graham", "ben_graham"),

    ("CLAHE", "clahe"),

    ("Resize", "resize"),

    ("Normalize", "normalize"),

]

IMAGE_SIZE = 0.15

FIGURE_WIDTH = 20
FIGURE_HEIGHT = 5

TITLE_SIZE = 22
LABEL_SIZE = 15

###############################################################################
# Image Loading
###############################################################################

def load_rgb_image(image_path: Path):
    """
    Load a standard RGB image.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image:\n{image_path}"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    return image


###############################################################################

def load_normalized_image(file_path: Path):
    """
    Convert normalized image back to displayable RGB.
    """

    image = np.load(file_path)

    image = image.astype(np.float32)

    image = image - image.min()

    if image.max() > 0:
        image /= image.max()

    image = (255 * image).astype(np.uint8)

    return image


###############################################################################

def get_stage_image(project_root: Path, stage: str, filename: str):
    """
    Return image for a preprocessing stage.
    """

    if stage == "original":

        image_path = (
            project_root
            / "dataset"
            / "raw"
            / "train_images"
            / filename
        )

        return load_rgb_image(image_path)


    elif stage == "normalize":

        npy_path = (
            project_root
            / "outputs"
            / "EXP03"
            / "train"
            / "normalize"
            / filename.replace(".png", ".npy")
            .replace(".jpg", ".npy")
            .replace(".jpeg", ".npy")
        )

        return load_normalized_image(npy_path)


    else:

        image_path = (
            project_root
            / "outputs"
            / "EXP03"
            / "train"
            / stage
            / filename
        )

        return load_rgb_image(image_path)


###############################################################################

def collect_pipeline_images(project_root: Path):
    """
    Load one representative image through every preprocessing stage.
    """

    representative = representative_image(project_root)

    filename = representative.name

    images = []

    for title, stage in STAGES:

        image = get_stage_image(
            project_root,
            stage,
            filename,
        )

        images.append(

            (
                title,
                image,
            )

        )

    return images

###############################################################################
# Figure Construction
###############################################################################

def create_pipeline_figure(project_root: Path):
    """
    Create preprocessing workflow figure using real retinal images.
    """

    set_publication_style()

    images = collect_pipeline_images(project_root)

    fig = plt.figure(
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
        facecolor="white",
    )

    fig.suptitle(
        "Image Preprocessing Pipeline",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        y=0.98,
    )

    n = len(images)

    left_margin = 0.03
    right_margin = 0.03
    usable_width = 1 - left_margin - right_margin

    image_width = 0.12
    image_height = 0.62

    gap = (usable_width - n * image_width) / (n - 1)

    axes = []

    for i, (label, image) in enumerate(images):

        left = left_margin + i * (image_width + gap)

        ax = fig.add_axes(
            [
                left,
                0.23,
                image_width,
                image_height,
            ]
        )

        ax.imshow(image)
        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_linewidth(1.2)
            spine.set_edgecolor("black")

        ax.set_title(
            label,
            fontsize=LABEL_SIZE,
            pad=10,
        )

        axes.append(ax)

    # Draw arrows between panels
    for i in range(len(axes) - 1):

        box1 = axes[i].get_position()
        box2 = axes[i + 1].get_position()

        x1 = box1.x1
        x2 = box2.x0

        y = (box1.y0 + box1.y1) / 2

        arrow = FancyArrowPatch(
            (x1 + 0.003, y),
            (x2 - 0.003, y),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=2,
            color="black",
        )

        fig.add_artist(arrow)

    return fig

###############################################################################
# Export
###############################################################################

def generate_pipeline(project_root: Path):
    """
    Generate and save the preprocessing pipeline figure.
    """

    output_dir = get_visualization_dir(project_root)

    fig = create_pipeline_figure(project_root)

    output_png = output_dir / "preprocessing_pipeline.png"
    output_pdf = output_dir / "preprocessing_pipeline.pdf"
    output_svg = output_dir / "preprocessing_pipeline.svg"

    save_figure(fig, output_png, close=False)

    fig.savefig(
        output_pdf,
        dpi=600,
        bbox_inches="tight",
    )

    fig.savefig(
        output_svg,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)

    print()
    print("=" * 70)
    print("[OK] Preprocessing pipeline generated successfully")
    print(f"Output directory: {output_dir}")
    print("=" * 70)


###############################################################################
# Main
###############################################################################

if __name__ == "__main__":

    generate_pipeline(PROJECT_ROOT)