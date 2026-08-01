"""
==============================================================================
Publication-Quality Image Resolution Distribution
(Hexbin Density Plot)

Outputs
-------
outputs/
└── EXP03/
    └── visualization/
        image_resolution_distribution.png
        image_resolution_distribution.pdf
        image_resolution_distribution.svg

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

from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm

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

IMAGE_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "raw"
    / "train_images"
)

OUTPUT_DIR = get_visualization_dir(PROJECT_ROOT)

###############################################################################
# Dataset Columns
###############################################################################

IMAGE_COLUMN = "id_code"

###############################################################################
# Figure Settings
###############################################################################

FIGSIZE = (10, 8)

DPI = 600

TITLE_SIZE = 20

LABEL_SIZE = 15

TICK_SIZE = 12

TEXT_SIZE = 11

GRID_ALPHA = 0.20

###############################################################################
# Hexbin Parameters
###############################################################################

GRID_SIZE = 30

MIN_COUNT = 1

HEXBIN_CMAP = "viridis"

MEDIAN_COLOR = "#D32F2F"

ANNOTATION_FACE = "white"

ANNOTATION_EDGE = "#555555"

###############################################################################
# Load Dataset
###############################################################################

def load_dataset():
    """
    Load the training metadata.
    """

    df = pd.read_csv(TRAIN_CSV)

    return df


###############################################################################
# Extract Image Resolutions
###############################################################################

def extract_image_resolutions(df):
    """
    Extract width and height from every retinal image.
    """

    widths = []

    heights = []

    for image_id in df[IMAGE_COLUMN]:

        image_path = IMAGE_DIR / f"{image_id}.png"

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        height, width = image.shape[:2]

        widths.append(width)

        heights.append(height)

    resolution_df = pd.DataFrame(
        {
            "Width": widths,
            "Height": heights,
        }
    )

    return resolution_df


###############################################################################
# Statistics
###############################################################################

def resolution_statistics(df):
    """
    Compute summary statistics.
    """

    return {

        "n": len(df),

        "median_width": df["Width"].median(),

        "median_height": df["Height"].median(),

        "mean_width": df["Width"].mean(),

        "mean_height": df["Height"].mean(),

        "min_width": df["Width"].min(),

        "max_width": df["Width"].max(),

        "min_height": df["Height"].min(),

        "max_height": df["Height"].max(),

    }

###############################################################################
# Figure
###############################################################################

def create_image_resolution_distribution():

    set_publication_style()

    ###########################################################################
    # Load Data
    ###########################################################################

    df = load_dataset()

    resolution_df = extract_image_resolutions(df)

    stats = resolution_statistics(resolution_df)

    ###########################################################################
    # Figure
    ###########################################################################

    fig, ax = plt.subplots(
        figsize=FIGSIZE,
        dpi=DPI,
    )

    ###########################################################################
    # Hexbin Density Plot
    ###########################################################################

    hb = ax.hexbin(
        resolution_df["Width"],
        resolution_df["Height"],
        gridsize=GRID_SIZE,
        cmap=HEXBIN_CMAP,
        mincnt=MIN_COUNT,
        norm=LogNorm(),
        linewidths=0.2,
        edgecolors="white",
    )

    ###########################################################################
    # Colorbar
    ###########################################################################

    cbar = fig.colorbar(
        hb,
        ax=ax,
        pad=0.02,
    )

    cbar.set_label(
        "Number of Images",
        fontsize=LABEL_SIZE,
        fontweight="bold",
    )

    ###########################################################################
    # Median Reference Lines
    ###########################################################################

    ax.axvline(
        stats["median_width"],
        color=MEDIAN_COLOR,
        linestyle="--",
        linewidth=2,
    )

    ax.axhline(
        stats["median_height"],
        color=MEDIAN_COLOR,
        linestyle="--",
        linewidth=2,
    )

    ###########################################################################
    # Labels
    ###########################################################################

    ax.set_title(
        "Training Image Resolution Distribution",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=14,
    )

    ax.set_xlabel(
        "Image Width (pixels)",
        fontsize=LABEL_SIZE,
        fontweight="bold",
    )

    ax.set_ylabel(
        "Image Height (pixels)",
        fontsize=LABEL_SIZE,
        fontweight="bold",
    )

    ###########################################################################
    # Grid
    ###########################################################################

    ax.grid(
        linestyle="--",
        alpha=GRID_ALPHA,
    )

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)

    ###########################################################################
    # Statistics Box
    ###########################################################################

    summary = (
        f"n = {stats['n']:,}\n\n"
        f"Median\n"
        f"{stats['median_width']:.0f} × {stats['median_height']:.0f} px\n\n"
        f"Range\n"
        f"{stats['min_width']:.0f}–{stats['max_width']:.0f} px\n"
        f"{stats['min_height']:.0f}–{stats['max_height']:.0f} px"
    )

    ax.text(
        0.98,
        0.02,
        summary,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=TEXT_SIZE,
        bbox=dict(
            facecolor=ANNOTATION_FACE,
            edgecolor=ANNOTATION_EDGE,
            boxstyle="round,pad=0.5",
            alpha=0.95,
        ),
    )

    ###########################################################################
    # Legend
    ###########################################################################

    legend = [

        Line2D(
            [0],
            [0],
            color=MEDIAN_COLOR,
            linestyle="--",
            linewidth=2,
            label="Median Resolution",
        ),

    ]

    ax.legend(
        handles=legend,
        loc="upper left",
        frameon=False,
    )

    fig.tight_layout()

    return fig

###############################################################################
# Export
###############################################################################

def generate_image_resolution_distribution():
    """
    Generate publication-quality image resolution distribution figure.
    """

    fig = create_image_resolution_distribution()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_figure(
        fig,
        OUTPUT_DIR / "image_resolution_distribution.png",
    )

    fig.savefig(
        OUTPUT_DIR / "image_resolution_distribution.pdf",
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        OUTPUT_DIR / "image_resolution_distribution.svg",
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("\n" + "=" * 70)
    print("Publication-quality image resolution distribution generated.")
    print(f"Saved to: {OUTPUT_DIR}")
    print("=" * 70)


###############################################################################
# Main
###############################################################################

def main():

    generate_image_resolution_distribution()


if __name__ == "__main__":

    main()