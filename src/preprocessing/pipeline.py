"""
==============================================================================
Experiment 03 : Image Preprocessing Pipeline
==============================================================================

Pipeline

Raw Images
    ↓
Border Crop
    ↓
Ben Graham
    ↓
CLAHE
    ↓
Resize (224 × 224)
    ↓
Normalization

Author : Sujal Gupta
==============================================================================
"""

from pathlib import Path

from src.utils.create_exp03_structure import create_exp03_structure

from src.preprocessing.border_crop import border_crop_dataset
from src.preprocessing.ben_graham import ben_graham_dataset
from src.preprocessing.clahe import clahe_dataset
from src.preprocessing.resize import resize_dataset
from src.preprocessing.normalize import normalize_dataset
from src.preprocessing.report_generator import generate_reports


def preprocessing_pipeline(project_root: Path):

    print("\nCreating Experiment 03 folder structure...")
    create_exp03_structure(project_root)

    datasets = {
        "train": "train_images",
        "val": "val_images",
        "test": "test_images",
    }

    output_root = (
        project_root
        / "outputs"
        / "EXP03"
    )

    print("\n" + "=" * 70)
    print("IMAGE PREPROCESSING")
    print("=" * 70)

    for split, folder in datasets.items():

        print("\n" + "-" * 70)
        print(f"Processing {split.upper()} dataset")
        print("-" * 70)

        input_dir = (
            project_root
            / "dataset"
            / "raw"
            / folder
        )

        split_dir = output_root / split

        border_crop_dir = split_dir / "border_crop"
        ben_graham_dir = split_dir / "ben_graham"
        clahe_dir = split_dir / "clahe"
        resize_dir = split_dir / "resize"
        normalize_dir = split_dir / "normalize"

        print("Step 1/5 : Border Crop")
        border_crop_dataset(
            input_dir,
            border_crop_dir,
        )

        print("Step 2/5 : Ben Graham")
        ben_graham_dataset(
            border_crop_dir,
            ben_graham_dir,
        )

        print("Step 3/5 : CLAHE")
        clahe_dataset(
            ben_graham_dir,
            clahe_dir,
        )

        print("Step 4/5 : Resize")
        resize_dataset(
            clahe_dir,
            resize_dir,
        )

        print("Step 5/5 : Normalize")
        normalize_dataset(
            resize_dir,
            normalize_dir,
        )

        print(f"\n✓ {split.upper()} completed.")

    print("\nGenerating reports...")
    generate_reports(project_root)
    print("✓ Reports generated successfully.")

    print("\n" + "=" * 70)
    print("Experiment 03 completed successfully.")
    print("=" * 70)