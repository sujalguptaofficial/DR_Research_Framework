"""
==============================================================================
Visualization Style Configuration

This module defines the publication-quality plotting style used throughout
the DR Research Framework.

All figures generated in Experiment 03 should import this module.

Author : Sujal Gupta
==============================================================================
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Figure Parameters
# ---------------------------------------------------------------------

FIGURE_DPI = 600
SAVE_DPI = 600

FIGURE_FACE_COLOR = "white"

FONT_FAMILY = "DejaVu Sans"

TITLE_SIZE = 22
SUBTITLE_SIZE = 18
LABEL_SIZE = 16
TICK_SIZE = 13

LINE_WIDTH = 2.2

TITLE_WEIGHT = "bold"

IMAGE_CMAP = None


# ---------------------------------------------------------------------
# Apply Global Style
# ---------------------------------------------------------------------

def set_publication_style():

    mpl.rcParams.update({

        "figure.dpi": FIGURE_DPI,
        "savefig.dpi": SAVE_DPI,

        "figure.facecolor": FIGURE_FACE_COLOR,
        "savefig.facecolor": FIGURE_FACE_COLOR,

        "font.family": FONT_FAMILY,

        "axes.titlesize": TITLE_SIZE,
        "axes.titleweight": TITLE_WEIGHT,

        "axes.labelsize": LABEL_SIZE,

        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,

        "axes.linewidth": 1.2,

        "grid.linewidth": 0.8,

        "legend.fontsize": 14,

        "savefig.bbox": "tight",

        "savefig.pad_inches": 0.08

    })


# ---------------------------------------------------------------------
# Create Figure
# ---------------------------------------------------------------------

def create_figure(figsize):

    set_publication_style()

    fig = plt.figure(
        figsize=figsize,
        facecolor=FIGURE_FACE_COLOR
    )

    return fig


# ---------------------------------------------------------------------
# Save Figure
# ---------------------------------------------------------------------

def save_figure(fig, output_path: Path, close: bool = True):

    fig.savefig(
        output_path,
        dpi=SAVE_DPI,
        bbox_inches="tight",
        facecolor=FIGURE_FACE_COLOR
    )

    if close:
        plt.close(fig)