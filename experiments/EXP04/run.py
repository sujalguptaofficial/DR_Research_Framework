"""EXP04 Milestone 2 entry point: validate and build TensorFlow datasets."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.config import load_exp04_config
from src.training.project_structure import (
    DatasetValidationError,
    validate_exp04_dataset,
    write_validation_report,
)
from src.training.tf_dataset import (
    TensorFlowDependencyError,
    build_exp04_datasets,
    set_tensorflow_seed,
)


def parse_arguments() -> argparse.Namespace:
    """Read an optional configuration path and an optional batch-check skip flag."""

    parser = argparse.ArgumentParser(
        description="Validate EXP04 data and build leakage-safe tf.data datasets."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "exp04_training.yaml",
        help="Path to the EXP04 YAML configuration file.",
    )
    parser.add_argument(
        "--skip-batch-check",
        action="store_true",
        help="Validate inputs and save the report without constructing TensorFlow datasets.",
    )
    return parser.parse_args()


def configure_logging(output_dir: Path) -> None:
    """Send concise progress to the terminal and a full record to EXP04 logs."""

    log_directory = output_dir / "logs"
    log_directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_directory / "dataset_loader.log", encoding="utf-8"),
        ],
        force=True,
    )


def print_validation_summary(report: Any) -> None:
    """Print the small, human-readable proof that data integrity checks passed."""

    print("\nDataset validation passed")
    print("-" * 70)
    for split_name, split in report.splits.items():
        print(
            f"{split_name.capitalize():<10} {split.record_count:>4} images "
            f"| classes: {split.class_distribution}"
        )
    print(f"Split overlaps: {report.cross_split_overlaps}")


def inspect_first_batches(datasets: Any) -> None:
    """Materialize one batch per split to prove shapes, labels, and loading work."""

    print("\nTensorFlow batch check")
    print("-" * 70)
    for split_name, dataset in (
        ("train", datasets.train),
        ("valid", datasets.valid),
        ("test", datasets.test),
    ):
        images, labels = next(iter(dataset.take(1)))
        print(
            f"{split_name.capitalize():<10} images={tuple(images.shape)} "
            f"dtype={images.dtype.name} | labels={tuple(labels.shape)} "
            f"dtype={labels.dtype.name}"
        )


def main() -> int:
    """Run the entire Milestone 2 preflight and optional TensorFlow batch check."""

    arguments = parse_arguments()
    try:
        config = load_exp04_config(arguments.config, PROJECT_ROOT)
        config.data.paths.output_dir.mkdir(parents=True, exist_ok=True)
        configure_logging(config.data.paths.output_dir)

        print("=" * 70)
        print("DR Research Framework")
        print("Experiment 04 : Milestone 2 — Dataset Loader & Augmentation")
        print("=" * 70)
        print(f"Configuration: {config.config_path}")
        print("Validating CSV metadata, EXP03 arrays, and split isolation...")

        report = validate_exp04_dataset(config)
        report_path = config.data.paths.output_dir / "dataset_validation.json"
        write_validation_report(report, report_path)
        print_validation_summary(report)
        print(f"Validation artifact: {report_path}")

        if arguments.skip_batch_check:
            print("\nBatch check skipped. Dataset integrity verification completed.")
            return 0

        set_tensorflow_seed(config.seed)
        datasets = build_exp04_datasets(config, report)
        inspect_first_batches(datasets)
        print("\nMilestone 2 completed: datasets are ready for future CNN training.")
        return 0
    except (DatasetValidationError, FileNotFoundError, TensorFlowDependencyError, ValueError) as error:
        logging.getLogger(__name__).error("EXP04 Milestone 2 stopped safely: %s", error)
        print(f"\nERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
