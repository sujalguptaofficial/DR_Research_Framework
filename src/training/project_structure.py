"""EXP04 filesystem discovery and leakage-safe data integrity validation.

This module deliberately contains no TensorFlow code.  It is the gatekeeper
that proves the three CSV files and their EXP03-normalized arrays describe the
same, disjoint dataset before any training pipeline is constructed.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import logging
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from src.training.config import DataPaths, EXP04Config


LOGGER = logging.getLogger(__name__)
SPLIT_NAMES = ("train", "valid", "test")


class DatasetValidationError(ValueError):
    """Raised when EXP04 input data is unsafe or inconsistent."""


@dataclass(frozen=True)
class ValidatedSplit:
    """One validated CSV split and the exact arrays it is allowed to use."""

    name: str
    csv_path: Path
    normalized_dir: Path
    image_paths: tuple[Path, ...]
    labels: tuple[int, ...]
    class_distribution: dict[int, int]
    fingerprint: str

    @property
    def record_count(self) -> int:
        """Return the number of CSV records and normalized arrays."""

        return len(self.labels)

    def to_dict(self) -> dict[str, object]:
        """Return JSON-safe provenance information without listing every path."""

        return {
            "name": self.name,
            "csv_path": str(self.csv_path),
            "normalized_dir": str(self.normalized_dir),
            "record_count": self.record_count,
            "class_distribution": self.class_distribution,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class DatasetValidationReport:
    """Validated split manifests and cross-split leakage-check results."""

    splits: Mapping[str, ValidatedSplit]
    cross_split_overlaps: dict[str, int]
    image_shape: tuple[int, int, int]
    image_dtype: str
    array_contents_validated: bool

    def to_dict(self) -> dict[str, object]:
        """Convert validation results into a portable experiment artifact."""

        return {
            "status": "passed",
            "image_shape": list(self.image_shape),
            "image_dtype": self.image_dtype,
            "array_contents_validated": self.array_contents_validated,
            "cross_split_overlaps": self.cross_split_overlaps,
            "splits": {name: split.to_dict() for name, split in self.splits.items()},
        }


class ProjectStructure:
    """Centralized EXP04 locations, optionally supplied by YAML configuration.

    ``ProjectStructure(project_root)`` remains supported for compatibility with
    the original Milestone 2.1 module.  The EXP04 runner passes configured
    paths, so normal operation never hardcodes a user-specific directory.
    """

    def __init__(self, project_root: Path, paths: DataPaths | None = None) -> None:
        self.project_root = Path(project_root).resolve()
        self.dataset_root = self.project_root / "dataset" / "raw"
        self.exp03_root = self.project_root / "outputs" / "EXP03"

        if paths is None:
            self.train_csv = self.dataset_root / "train.csv"
            self.valid_csv = self.dataset_root / "valid.csv"
            self.test_csv = self.dataset_root / "test.csv"
            self.train_normalized = self.exp03_root / "train" / "normalize"
            self.valid_normalized = self.exp03_root / "val" / "normalize"
            self.test_normalized = self.exp03_root / "test" / "normalize"
            self.output_dir = self.project_root / "outputs" / "EXP04"
        else:
            self.train_csv = paths.train_csv
            self.valid_csv = paths.valid_csv
            self.test_csv = paths.test_csv
            self.train_normalized = paths.train_normalized
            self.valid_normalized = paths.valid_normalized
            self.test_normalized = paths.test_normalized
            self.output_dir = paths.output_dir

    def csv_for(self, split_name: str) -> Path:
        """Return the configured CSV location for ``train``, ``valid``, or ``test``."""

        return {
            "train": self.train_csv,
            "valid": self.valid_csv,
            "test": self.test_csv,
        }[split_name]

    def normalized_dir_for(self, split_name: str) -> Path:
        """Return the EXP03 normalized-array directory for one named split."""

        return {
            "train": self.train_normalized,
            "valid": self.valid_normalized,
            "test": self.test_normalized,
        }[split_name]


def _validate_csv_schema(
    csv_path: Path,
    id_column: str,
    label_column: str,
    num_classes: int,
) -> pd.DataFrame:
    """Load and validate CSV columns, image IDs, and integer DR labels."""

    if not csv_path.is_file():
        raise FileNotFoundError(f"Required split CSV was not found: {csv_path}")

    frame = pd.read_csv(csv_path, dtype={id_column: "string"})
    missing_columns = {id_column, label_column}.difference(frame.columns)
    if missing_columns:
        raise DatasetValidationError(
            f"{csv_path.name} is missing required columns: {sorted(missing_columns)}"
        )
    if frame.empty:
        raise DatasetValidationError(f"{csv_path.name} contains no records.")
    if frame[id_column].isna().any() or (frame[id_column].str.strip() == "").any():
        raise DatasetValidationError(f"{csv_path.name} contains an empty image ID.")
    unsafe_ids = [
        image_id
        for image_id in frame[id_column].tolist()
        if Path(image_id).name != image_id or image_id in {".", ".."}
    ]
    if unsafe_ids:
        raise DatasetValidationError(
            f"{csv_path.name} contains an unsafe image ID, for example: "
            f"{unsafe_ids[:5]}"
        )
    if frame[id_column].duplicated().any():
        examples = frame.loc[frame[id_column].duplicated(), id_column].head(5).tolist()
        raise DatasetValidationError(
            f"{csv_path.name} contains duplicate image IDs, for example: {examples}"
        )
    if frame[label_column].isna().any():
        raise DatasetValidationError(f"{csv_path.name} contains a missing diagnosis label.")

    labels = pd.to_numeric(frame[label_column], errors="coerce")
    if labels.isna().any() or not np.equal(labels, np.floor(labels)).all():
        raise DatasetValidationError(
            f"{csv_path.name} diagnosis values must be whole numbers from 0 to "
            f"{num_classes - 1}."
        )
    labels = labels.astype(np.int32)
    if not labels.between(0, num_classes - 1).all():
        invalid = sorted(labels[~labels.between(0, num_classes - 1)].unique().tolist())
        raise DatasetValidationError(
            f"{csv_path.name} contains labels outside 0..{num_classes - 1}: {invalid}"
        )

    validated = frame[[id_column]].copy()
    validated[id_column] = validated[id_column].str.strip()
    validated[label_column] = labels
    return validated


def _file_fingerprint(csv_path: Path, image_paths: Iterable[Path]) -> str:
    """Create a lightweight content manifest used to version disk caches."""

    digest = sha256()
    digest.update(csv_path.read_bytes())
    for image_path in image_paths:
        stats = image_path.stat()
        digest.update(image_path.name.encode("utf-8"))
        digest.update(str(stats.st_size).encode("ascii"))
        digest.update(str(stats.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def _validate_array(
    image_path: Path,
    expected_shape: tuple[int, int, int],
    expected_dtype: str,
) -> None:
    """Check one memory-mapped EXP03 array without loading all arrays into RAM."""

    try:
        image = np.load(image_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        raise DatasetValidationError(
            f"Unable to read normalized array '{image_path}': {error}"
        ) from error

    if image.shape != expected_shape:
        raise DatasetValidationError(
            f"{image_path.name} has shape {image.shape}; expected {expected_shape}."
        )
    if str(image.dtype) != expected_dtype:
        raise DatasetValidationError(
            f"{image_path.name} has dtype {image.dtype}; expected {expected_dtype}."
        )
    if not np.isfinite(image).all():
        raise DatasetValidationError(f"{image_path.name} contains NaN or infinity.")


def _validate_split(
    structure: ProjectStructure,
    split_name: str,
    config: EXP04Config,
) -> tuple[ValidatedSplit, set[str]]:
    """Validate one split and return its exact permitted image paths and labels."""

    csv_path = structure.csv_for(split_name)
    normalized_dir = structure.normalized_dir_for(split_name)
    if not normalized_dir.is_dir():
        raise FileNotFoundError(
            f"Required normalized directory was not found: {normalized_dir}"
        )

    frame = _validate_csv_schema(
        csv_path,
        config.data.id_column,
        config.data.label_column,
        config.data.num_classes,
    )
    ids = frame[config.data.id_column].tolist()
    image_paths = tuple(normalized_dir / f"{image_id}.npy" for image_id in ids)
    missing_paths = [path.name for path in image_paths if not path.is_file()]
    if missing_paths:
        raise DatasetValidationError(
            f"{split_name} is missing {len(missing_paths)} normalized arrays, for "
            f"example: {missing_paths[:5]}"
        )

    available_ids = {path.stem for path in normalized_dir.glob("*.npy")}
    expected_ids = set(ids)
    unexpected_ids = sorted(available_ids.difference(expected_ids))
    if unexpected_ids:
        raise DatasetValidationError(
            f"{split_name} normalized directory contains {len(unexpected_ids)} arrays "
            f"not listed in {csv_path.name}, for example: {unexpected_ids[:5]}"
        )

    if config.data.validate_array_contents:
        for image_path in image_paths:
            _validate_array(
                image_path,
                config.data.image_shape,
                config.data.image_dtype,
            )

    labels = tuple(int(value) for value in frame[config.data.label_column].tolist())
    class_counts = pd.Series(labels).value_counts().sort_index()
    class_distribution = {
        class_index: int(class_counts.get(class_index, 0))
        for class_index in range(config.data.num_classes)
    }
    validated_split = ValidatedSplit(
        name=split_name,
        csv_path=csv_path,
        normalized_dir=normalized_dir,
        image_paths=image_paths,
        labels=labels,
        class_distribution=class_distribution,
        fingerprint=_file_fingerprint(csv_path, image_paths),
    )
    return validated_split, expected_ids


def validate_exp04_dataset(config: EXP04Config) -> DatasetValidationReport:
    """Verify all EXP04 inputs and reject data leakage before dataset creation.

    The function checks file locations, CSV schema, ID uniqueness, label ranges,
    CSV-to-array mapping, orphan arrays, array shape/dtype/finiteness, and every
    pairwise split overlap.  A non-empty overlap is a hard error because an
    image in two splits would invalidate evaluation.
    """

    structure = ProjectStructure(config.project_root, config.data.paths)
    validated_splits: dict[str, ValidatedSplit] = {}
    split_ids: dict[str, set[str]] = {}

    for split_name in SPLIT_NAMES:
        validated_split, ids = _validate_split(structure, split_name, config)
        validated_splits[split_name] = validated_split
        split_ids[split_name] = ids
        LOGGER.info(
            "Validated %s: %d records, class distribution=%s",
            split_name,
            validated_split.record_count,
            validated_split.class_distribution,
        )

    pair_names = (("train", "valid"), ("train", "test"), ("valid", "test"))
    overlaps: dict[str, int] = {}
    for left_name, right_name in pair_names:
        overlapping_ids = split_ids[left_name].intersection(split_ids[right_name])
        key = f"{left_name}_{right_name}"
        overlaps[key] = len(overlapping_ids)
        if overlapping_ids:
            examples = sorted(overlapping_ids)[:5]
            raise DatasetValidationError(
                f"Data leakage: {left_name} and {right_name} share "
                f"{len(overlapping_ids)} image IDs, for example: {examples}"
            )

    return DatasetValidationReport(
        splits=validated_splits,
        cross_split_overlaps=overlaps,
        image_shape=config.data.image_shape,
        image_dtype=config.data.image_dtype,
        array_contents_validated=config.data.validate_array_contents,
    )


def verify_project_structure(project_root: Path) -> bool:
    """Preserve the original Milestone 2.1 validation entry point.

    This compatibility wrapper verifies locations and matching file counts.  The
    EXP04 runner calls :func:`validate_exp04_dataset` for the stronger,
    configuration-driven validation used in training.
    """

    structure = ProjectStructure(project_root)
    required_items = {
        "train.csv": structure.train_csv,
        "valid.csv": structure.valid_csv,
        "test.csv": structure.test_csv,
        "train normalize": structure.train_normalized,
        "validation normalize": structure.valid_normalized,
        "test normalize": structure.test_normalized,
    }
    for name, path in required_items.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing required item '{name}': {path}")

    for split_name in SPLIT_NAMES:
        csv_records = len(pd.read_csv(structure.csv_for(split_name)))
        array_count = len(list(structure.normalized_dir_for(split_name).glob("*.npy")))
        if csv_records != array_count:
            raise DatasetValidationError(
                f"Mismatch in {split_name}: {csv_records} CSV records but "
                f"{array_count} normalized arrays."
            )
    return True


def write_validation_report(
    report: DatasetValidationReport,
    output_path: Path,
) -> None:
    """Write the validated data manifest as reproducibility evidence."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(report.to_dict(), stream, indent=2, sort_keys=True)
        stream.write("\n")


__all__ = [
    "DatasetValidationError",
    "DatasetValidationReport",
    "ProjectStructure",
    "ValidatedSplit",
    "validate_exp04_dataset",
    "verify_project_structure",
    "write_validation_report",
]
