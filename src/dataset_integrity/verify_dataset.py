"""
Dataset verification module for Experiment 01.
"""

from pathlib import Path

from src.dataset_integrity.checks import (
    check_raw_folder,
    check_train_csv,
    check_train_images,
    check_valid_csv,
    check_valid_images,
    check_test_csv,
    check_test_images,
)

from src.dataset_integrity.statistics import dataset_statistics

def verify_dataset(project_root: Path) -> bool:
    """
    Verify that the dataset directory exists.
    """

    dataset_path = project_root / "dataset"
    raw_path = dataset_path / "raw"
    train_csv = raw_path / "train.csv"
    train_images = raw_path / "train_images"

    print("=" * 60)
    print("DATASET VERIFICATION")
    print("=" * 60)

    print(f"Project Root : {project_root}")
    print(f"Dataset Path : {dataset_path}")

    # Check raw folder
    if not raw_path.exists():
        print("dataset/raw not found.")
        return False

    print("dataset/raw found.")

    # Check CSV
    if not train_csv.exists():
        print("train.csv not found.")
        return False

    print("train.csv found.")

    # Check images
    if not train_images.exists():
        print("train_images folder not found.")
        return False

    print("train_images folder found.")

    check_raw_folder(dataset_path)
    check_train_csv(dataset_path)
    check_train_images(dataset_path)

    check_valid_csv(dataset_path)
    check_valid_images(dataset_path)

    check_test_csv(dataset_path)
    check_test_images(dataset_path)

    dataset_statistics(dataset_path)

    print("\nBasic dataset verification completed successfully.")

    return True