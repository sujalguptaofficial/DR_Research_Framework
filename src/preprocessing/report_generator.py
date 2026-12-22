"""
==============================================================================
Report Generator

Automatically generates

report/
    image_statistics.csv
    class_distribution.csv
    preprocessing_summary.csv
    preprocessing_report.txt

Author : Sujal Gupta
==============================================================================
"""

from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

###############################################################################
# Helper
###############################################################################

def save_csv(df, output_file):
    """
    Save dataframe as CSV.
    """

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_file,
        index=False,
    )

###############################################################################
# Main Function
###############################################################################

def generate_reports(project_root: Path):
    """
    Generate all preprocessing reports.
    """

    report_dir = (
        project_root
        / "report"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_csv = (
        project_root
        / "dataset"
        / "raw"
        / "train.csv"
    )

    val_csv = (
        project_root
        / "dataset"
        / "raw"
        / "valid.csv"
    )

    test_csv = (
        project_root
        / "dataset"
        / "raw"
        / "test.csv"
    )

    train_df = pd.read_csv(train_csv)

    val_df = pd.read_csv(val_csv)

    test_df = pd.read_csv(test_csv)

    train_dir = (
        project_root
        / "dataset"
        / "raw"
        / "train_images"
    )

    widths = []

    heights = []

    for image_id in train_df["id_code"]:

        image_path = train_dir / f"{image_id}.png"

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        h, w = image.shape[:2]

        heights.append(h)

        widths.append(w)

            ############################################################################
    # Image Statistics
    ############################################################################

    image_statistics = pd.DataFrame(
        {
            "Statistic": [
                "Number of Images",
                "Minimum Width",
                "Maximum Width",
                "Mean Width",
                "Median Width",
                "Minimum Height",
                "Maximum Height",
                "Mean Height",
                "Median Height",
            ],
            "Value": [
                len(widths),
                int(np.min(widths)),
                int(np.max(widths)),
                round(np.mean(widths), 2),
                int(np.median(widths)),
                int(np.min(heights)),
                int(np.max(heights)),
                round(np.mean(heights), 2),
                int(np.median(heights)),
            ],
        }
    )

    save_csv(
        image_statistics,
        report_dir / "image_statistics.csv",
    )

    print("[OK] image_statistics.csv generated")

        ############################################################################
    # Class Distribution
    ############################################################################

    class_distribution = (
        train_df["diagnosis"]
        .value_counts()
        .sort_index()
        .rename_axis("Grade")
        .reset_index(name="Number of Images")
    )

    total_images = class_distribution["Number of Images"].sum()

    class_distribution["Percentage (%)"] = (
        class_distribution["Number of Images"]
        / total_images
        * 100
    ).round(2)

    save_csv(
        class_distribution,
        report_dir / "class_distribution.csv",
    )

    print("[OK] class_distribution.csv generated")

        ############################################################################
    # Preprocessing Summary
    ############################################################################

    preprocessing_summary = pd.DataFrame(
        {
            "Step": [
                "Border Crop",
                "Ben Graham",
                "CLAHE",
                "Resize",
                "Normalization",
            ],
            "Status": [
                "Completed",
                "Completed",
                "Completed",
                "Completed",
                "Completed",
            ],
            "Output": [
                "Border removed",
                "Contrast enhanced (Ben Graham)",
                "CLAHE applied",
                "224 x 224 pixels",
                "Pixel values normalized",
            ],
        }
    )

    save_csv(
        preprocessing_summary,
        report_dir / "preprocessing_summary.csv",
    )

    print("[OK] preprocessing_summary.csv generated")

        ############################################################################
    # Preprocessing Report
    ############################################################################

    report_file = report_dir / "preprocessing_report.txt"

    with open(
        report_file,
        "w",
        encoding="utf-8",
    ) as f:

        f.write("=" * 70 + "\n")
        f.write("EXPERIMENT 03 : IMAGE PREPROCESSING REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write(
            f"Report Generated : "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        )

        f.write("Dataset Summary\n")
        f.write("-" * 70 + "\n")

        f.write(f"Training Images   : {len(train_df)}\n")
        f.write(f"Validation Images : {len(val_df)}\n")
        f.write(f"Testing Images    : {len(test_df)}\n")
        f.write(
            f"Total Images      : "
            f"{len(train_df) + len(val_df) + len(test_df)}\n\n"
        )

        f.write("Image Statistics\n")
        f.write("-" * 70 + "\n")

        f.write(f"Minimum Width  : {min(widths)} pixels\n")
        f.write(f"Maximum Width  : {max(widths)} pixels\n")
        f.write(f"Average Width  : {np.mean(widths):.2f} pixels\n")
        f.write(f"Median Width   : {np.median(widths):.2f} pixels\n\n")

        f.write(f"Minimum Height : {min(heights)} pixels\n")
        f.write(f"Maximum Height : {max(heights)} pixels\n")
        f.write(f"Average Height : {np.mean(heights):.2f} pixels\n")
        f.write(f"Median Height  : {np.median(heights):.2f} pixels\n\n")

        f.write("Preprocessing Pipeline\n")
        f.write("-" * 70 + "\n")

        pipeline_steps = [
            "1. Border Crop",
            "2. Ben Graham Enhancement",
            "3. CLAHE",
            "4. Resize (224 x 224)",
            "5. Normalization",
        ]

        for step in pipeline_steps:
            f.write(f"{step}\n")

        f.write("\n")

        f.write("Class Distribution (Training Set)\n")
        f.write("-" * 70 + "\n")

        for _, row in class_distribution.iterrows():
            f.write(
                f"Grade {row['Grade']} : "
                f"{row['Number of Images']} images "
                f"({row['Percentage (%)']:.2f}%)\n"
            )

        f.write("\n")
        f.write("=" * 70 + "\n")
        f.write("End of Report\n")
        f.write("=" * 70 + "\n")

    print("[OK] preprocessing_report.txt generated")

if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]

    generate_reports(project_root)