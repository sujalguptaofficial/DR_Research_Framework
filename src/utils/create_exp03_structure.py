"""
==============================================================================
Experiment 03 Folder Structure Creator
==============================================================================

This utility creates the complete directory structure required for
Experiment 03 (Image Preprocessing).

The function is safe to call multiple times because mkdir() uses
exist_ok=True.

Author : Sujal Gupta
Project: DR Research Framework
==============================================================================
"""

from pathlib import Path


def create_exp03_structure(project_root: Path) -> Path:
    """
    Create the complete directory structure for Experiment 03.

    Structure created:

    outputs/
    └── EXP03/
        ├── train/
        │   ├── border_crop/
        │   ├── ben_graham/
        │   ├── clahe/
        │   ├── resize/
        │   └── normalize/
        │
        ├── val/
        │   ├── border_crop/
        │   ├── ben_graham/
        │   ├── clahe/
        │   ├── resize/
        │   └── normalize/
        │
        ├── test/
        │   ├── border_crop/
        │   ├── ben_graham/
        │   ├── clahe/
        │   ├── resize/
        │   └── normalize/
        │
        ├── report/
        │   ├── preprocessing_report.txt
        │   ├── image_statistics.csv
        │   ├── preprocessing_summary.csv
        │   └── class_distribution.csv
        │
        └── visualization/
            ├── preprocessing_pipeline.png
            ├── grade0_comparison.png
            ├── grade1_comparison.png
            ├── grade2_comparison.png
            ├── grade3_comparison.png
            └── grade4_comparison.png
    """

    exp03 = project_root / "outputs" / "EXP03"

    preprocessing_steps = [
        "border_crop",
        "ben_graham",
        "clahe",
        "resize",
        "normalize",
    ]

    dataset_splits = [
        "train",
        "val",
        "test",
    ]

    # ------------------------------------------------------------------
    # Create preprocessing folders
    # ------------------------------------------------------------------

    for split in dataset_splits:

        split_dir = exp03 / split
        split_dir.mkdir(parents=True, exist_ok=True)

        for step in preprocessing_steps:
            (split_dir / step).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Report folder
    # ------------------------------------------------------------------

    report_dir = exp03 / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    report_files = [
        "preprocessing_report.txt",
        "image_statistics.csv",
        "preprocessing_summary.csv",
        "class_distribution.csv",
    ]

    for file in report_files:
        (report_dir / file).touch(exist_ok=True)

    # ------------------------------------------------------------------
    # Visualization folder
    # ------------------------------------------------------------------

    visualization_dir = exp03 / "visualization"
    visualization_dir.mkdir(parents=True, exist_ok=True)

    visualization_files = [
        "preprocessing_pipeline.png",
        "grade0_comparison.png",
        "grade1_comparison.png",
        "grade2_comparison.png",
        "grade3_comparison.png",
        "grade4_comparison.png",
    ]

    for file in visualization_files:
        (visualization_dir / file).touch(exist_ok=True)

    return exp03


# =============================================================================
# Run directly (optional)
# =============================================================================

if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]

    create_exp03_structure(project_root)

    print("=" * 70)
    print("Experiment 03 folder structure created successfully.")
    print("=" * 70)