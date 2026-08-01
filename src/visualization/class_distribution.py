"""
==============================================================================
Publication-quality Class Distribution Figure

Creates

outputs/
└── EXP03/
    └── visualization/
        class_distribution.png
        class_distribution.pdf
        class_distribution.svg

Author: Sujal Gupta
==============================================================================
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.offsetbox import OffsetImage
from matplotlib.offsetbox import AnnotationBbox

from matplotlib.patches import Circle

from src.visualization.style import (
    set_publication_style,
    save_figure,
)

from src.visualization.utils import (
    get_visualization_dir,
)

###############################################################################
# Dataset
###############################################################################

TRAIN_CSV = (
    PROJECT_ROOT
    / "dataset"
    / "raw"
    / "train.csv"
)

NORMALIZE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "EXP03"
    / "train"
    / "normalize"
)

OUTPUT_DIR = get_visualization_dir(PROJECT_ROOT)

###############################################################################
# Dataset Columns
###############################################################################

IMAGE_COLUMN = "id_code"

LABEL_COLUMN = "diagnosis"

###############################################################################
# DR Grades
###############################################################################

GRADES = [0, 1, 2, 3, 4]

GRADE_NAMES = [

    "No DR",

    "Mild",

    "Moderate",

    "Severe",

    "PDR",

]

###############################################################################
# Publication Style
###############################################################################

FIGSIZE = (11, 8)

DPI = 600

TITLE_SIZE = 20

LABEL_SIZE = 15

TICK_SIZE = 13

COUNT_SIZE = 13

IMAGE_SIZE = 0.22

BAR_WIDTH = 0.58

###############################################################################
# Severity Color Palette
###############################################################################

BAR_COLORS = [

    "#2E7D32",      # Green

    "#8BC34A",      # Light Green

    "#F9A825",      # Yellow

    "#F57C00",      # Orange

    "#C62828",      # Red

]

###############################################################################
# Load Dataset
###############################################################################

def load_dataset():
    """
    Load the training dataset.
    """

    df = pd.read_csv(TRAIN_CSV)

    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)

    return df


###############################################################################
# Class Counts
###############################################################################

def get_class_counts(df):
    """
    Return image count for each DR grade.
    """

    return [

        int((df[LABEL_COLUMN] == grade).sum())

        for grade in GRADES

    ]


###############################################################################
# Representative Images
###############################################################################

def representative_ids(df):
    """
    Select one representative image for each class.

    The middle image (alphabetically) is used instead of the first image
    to reduce selection bias.
    """

    ids = {}

    for grade in GRADES:

        subset = (

            df[df[LABEL_COLUMN] == grade]

            .sort_values(IMAGE_COLUMN)

            .reset_index(drop=True)

        )

        middle = len(subset) // 2

        ids[grade] = subset.loc[middle, IMAGE_COLUMN]

    return ids


###############################################################################
# Image Loader
###############################################################################

def load_normalized_image(image_id):
    """
    Load a normalized retinal image (.npy) and convert it to RGB.
    """

    image_path = NORMALIZE_DIR / f"{image_id}.npy"

    image = np.load(image_path)

    image = image.astype(np.float32)

    image -= image.min()

    if image.max() > 0:

        image /= image.max()

    image = (255 * image).astype(np.uint8)

    if image.ndim == 2:

        image = np.stack([image] * 3, axis=-1)

    elif image.shape[-1] == 1:

        image = np.repeat(image, 3, axis=-1)

    return image


###############################################################################
# Circular Image
###############################################################################

def circular_image(image):
    """
    Create an RGBA circular retinal thumbnail.
    """

    h, w = image.shape[:2]

    size = min(h, w)

    image = image[:size, :size]

    yy, xx = np.ogrid[:size, :size]

    center = size / 2

    radius = size / 2 - 2

    mask = (xx - center) ** 2 + (yy - center) ** 2 <= radius ** 2

    rgba = np.zeros((size, size, 4), dtype=np.uint8)

    rgba[..., :3] = image

    rgba[..., 3] = mask.astype(np.uint8) * 255

    return rgba


###############################################################################
# Representative Images
###############################################################################

def get_representative_images(df):
    """
    Return circular representative image for each grade.
    """

    ids = representative_ids(df)

    images = {}

    for grade in GRADES:

        image = load_normalized_image(ids[grade])

        images[grade] = circular_image(image)

    return images

###############################################################################
# Figure
###############################################################################

def create_class_distribution():

    set_publication_style()

    df = load_dataset()

    counts = get_class_counts(df)

    images = get_representative_images(df)

    ###########################################################################
    # Figure Layout
    ###########################################################################

    fig = plt.figure(
        figsize=FIGSIZE,
        dpi=DPI,
        facecolor="white",
    )

    gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[5.2, 1.8],
        hspace=0.02,
    )

    ax = fig.add_subplot(gs[0])

    ax_bottom = fig.add_subplot(gs[1])

    ###########################################################################
    # Bar Plot
    ###########################################################################

    x = np.arange(len(GRADES))

    bars = ax.bar(
        x,
        counts,
        width=BAR_WIDTH,
        color=BAR_COLORS,
        edgecolor="#303030",
        linewidth=1.2,
    )

    ymax = max(counts)

    ###########################################################################
    # Count Labels
    ###########################################################################

    for bar, count in zip(bars, counts):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count + ymax * 0.025,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=COUNT_SIZE,
            fontweight="bold",
        )

    ###########################################################################
    # Axes Formatting
    ###########################################################################

    ax.set_xlim(-0.6, 4.6)

    ax.set_ylim(
        0,
        ymax * 1.12,
    )

    ax.set_ylabel(
        "Number of Images",
        fontsize=LABEL_SIZE,
        fontweight="bold",
    )

    ax.set_title(
        "Training Dataset Class Distribution",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=14,
    )

    ax.set_xticks(x)

    ax.set_xticklabels([])

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.8,
        alpha=0.35,
    )

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)

    ###########################################################################
    # Bottom Panel
    ###########################################################################

    ax_bottom.set_xlim(-0.6, 4.6)

    ax_bottom.set_ylim(0, 1)

    ax_bottom.axis("off")

    for grade in GRADES:

        ###############################################################
        # Grade Name
        ###############################################################

        ax_bottom.text(
            grade,
            0.93,
            GRADE_NAMES[grade],
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
        )

        ###############################################################
        # Circular Retina
        ###############################################################

        imagebox = OffsetImage(
            images[grade],
            zoom=IMAGE_SIZE,
        )

        annotation = AnnotationBbox(
            imagebox,
            (grade, 0.46),
            frameon=False,
        )

        ax_bottom.add_artist(annotation)

        ###############################################################
        # Grade Number
        ###############################################################

        ax_bottom.text(
            grade,
            0.05,
            f"Grade {grade}",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    return fig

###############################################################################
# Export
###############################################################################

def generate_class_distribution():
    """
    Generate publication-quality class distribution figure.
    """

    fig = create_class_distribution()

    output_dir = OUTPUT_DIR

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_figure(
        fig,
        output_dir / "class_distribution.png",
    )

    fig.savefig(
        output_dir / "class_distribution.pdf",
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        output_dir / "class_distribution.svg",
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("\n" + "=" * 70)
    print("Publication-quality class distribution figure generated successfully.")
    print(f"Saved to: {output_dir}")
    print("=" * 70)


###############################################################################
# Main
###############################################################################

def main():

    generate_class_distribution()


if __name__ == "__main__":

    main()