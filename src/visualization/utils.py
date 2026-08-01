"""
==============================================================================
Visualization Utilities

Common helper functions used by all visualization modules.

Author : Sujal Gupta
==============================================================================
"""

from pathlib import Path

import cv2
import numpy as np


# =============================================================================
# Project Paths
# =============================================================================

def get_visualization_dir(project_root: Path) -> Path:

    output_dir = (
        project_root
        / "outputs"
        / "EXP03"
        / "visualization"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return output_dir


# =============================================================================
# Image Loader
# =============================================================================

def load_image(image_path: Path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Cannot read image:\n{image_path}"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    return image


# =============================================================================
# Image Finder
# =============================================================================

def find_first_image(folder: Path):

    extensions = [
        "*.png",
        "*.jpg",
        "*.jpeg",
        "*.tif",
        "*.tiff",
    ]

    for extension in extensions:

        images = sorted(folder.glob(extension))

        if images:
            return images[0]

    raise FileNotFoundError(
        f"No images found in\n{folder}"
    )


# =============================================================================
# Representative Image
# =============================================================================

def representative_image(project_root: Path):

    folder = (
        project_root
        / "dataset"
        / "raw"
        / "train_images"
    )

    return find_first_image(folder)


# =============================================================================
# Image Name
# =============================================================================

def image_name(path: Path):

    return path.name


# =============================================================================
# Build Stage Path
# =============================================================================

def stage_image(project_root: Path, stage: str, filename: str):

    if stage == "original":

        return (
            project_root
            / "dataset"
            / "raw"
            / "train_images"
            / filename
        )

    return (
        project_root
        / "outputs"
        / "EXP03"
        / "train"
        / stage
        / filename
    )


# =============================================================================
# Figure Size
# =============================================================================

def inches(width_pixels, height_pixels, dpi=100):

    return (
        width_pixels / dpi,
        height_pixels / dpi,
    )