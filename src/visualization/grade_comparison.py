"""
==============================================================================
Publication-quality diabetic retinopathy grade comparison

Creates

grade0_comparison.png
grade1_comparison.png
grade2_comparison.png
grade3_comparison.png
grade4_comparison.png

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
import pandas as pd
import matplotlib.pyplot as plt

from src.visualization.style import (
    save_figure,
    set_publication_style,
)

from src.visualization.utils import (
    get_visualization_dir,
)

##############################################################################
# Configuration
##############################################################################

TRAIN_CSV = (
    PROJECT_ROOT
    / "dataset"
    / "raw"
    / "train.csv"
)

RAW_IMAGE_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "raw"
    / "train_images"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "EXP03"
    / "train"
)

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


##############################################################################
# Representative Images
##############################################################################

def representative_images():
    """
    Select one representative image for each DR grade.
    """

    df = pd.read_csv(TRAIN_CSV)

    image_column = df.columns[0]
    label_column = df.columns[1]

    representatives = {}

    for grade in range(5):

        row = (
            df[df[label_column] == grade]
            .sort_values(image_column)
            .iloc[0]
        )

        filename = row[image_column]

        if "." not in filename:
            filename += ".png"

        representatives[grade] = filename

    return representatives


##############################################################################
# Stage Image
##############################################################################

def get_stage_image(stage: str, filename: str):

    if stage == "original":

        return load_rgb_image(
            RAW_IMAGE_DIR / filename
        )

    elif stage == "normalize":

        return load_normalized_image(

            OUTPUT_DIR
            / "normalize"
            / filename.replace(".png", ".npy")
                      .replace(".jpg", ".npy")
                      .replace(".jpeg", ".npy")

        )

    else:

        return load_rgb_image(

            OUTPUT_DIR
            / stage
            / filename

        )

    ##############################################################################
# Figure Creation
##############################################################################

def create_grade_figure(grade: int, filename: str):
    """
    Create one comparison figure for a single DR grade.
    """

    set_publication_style()

    fig, axes = plt.subplots(
        1,
        len(STAGES),
        figsize=(18, 4),
        dpi=600,
        constrained_layout=True,
    )

    fig.suptitle(
        f"Representative Grade {grade} Retinal Image Across Preprocessing Stages",
        fontsize=18,
        fontweight="bold",
    )

    for ax, (label, stage) in zip(axes, STAGES):

        image = get_stage_image(stage, filename)

        ax.imshow(image)

        ax.set_title(
            label,
            fontsize=12,
            fontweight="bold",
            pad=10,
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

def generate_grade_comparisons():

    output_dir = get_visualization_dir(PROJECT_ROOT)

    representatives = representative_images()

    for grade, filename in representatives.items():

        fig = create_grade_figure(
            grade,
            filename,
        )

        png_file = output_dir / f"grade{grade}_comparison.png"
        pdf_file = output_dir / f"grade{grade}_comparison.pdf"
        svg_file = output_dir / f"grade{grade}_comparison.svg"

        save_figure(
            fig,
            png_file,
            close=False,
        )

        fig.savefig(
            pdf_file,
            dpi=600,
            bbox_inches="tight",
        )

        fig.savefig(
            svg_file,
            dpi=600,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"[OK] Grade {grade} comparison generated")


##############################################################################
# Main
##############################################################################

if __name__ == "__main__":

    generate_grade_comparisons()