"""Dataset verification and SHA-256 integrity audit for Experiment 01."""
from __future__ import annotations

import json
from pathlib import Path

from src.dataset_integrity.checks import (
    check_raw_folder,
    check_test_csv,
    check_test_images,
    check_train_csv,
    check_train_images,
    check_valid_csv,
    check_valid_images,
)
from src.dataset_integrity.deduplication import audit_raw_and_clean_splits
from src.dataset_integrity.statistics import dataset_statistics


def verify_dataset(project_root: Path) -> bool:
    """Verify raw APTOS 2019 directory layout and SHA-256 clean-split disjointness."""
    dataset_path = project_root / "dataset"
    raw_path = dataset_path / "raw"
    train_csv = raw_path / "train.csv"
    train_images = raw_path / "train_images"

    print("=" * 60)
    print("DATASET VERIFICATION AND SHA-256 INTEGRITY AUDIT")
    print("=" * 60)
    print(f"Dataset Path : {dataset_path}")

    if not raw_path.exists() or not train_csv.exists() or not train_images.exists():
        print("[MISSING] dataset/raw, train.csv, or train_images folder not found.")
        return False

    check_raw_folder(dataset_path)
    check_train_csv(dataset_path)
    check_train_images(dataset_path)
    check_valid_csv(dataset_path)
    check_valid_images(dataset_path)
    check_test_csv(dataset_path)
    check_test_images(dataset_path)
    dataset_statistics(dataset_path)

    audit = audit_raw_and_clean_splits(project_root, verify_rgb_pixels=False)
    print("\nSHA-256 Integrity Summary")
    print(json.dumps(audit, indent=2))
    print("\nDataset verification completed successfully.")
    return True
