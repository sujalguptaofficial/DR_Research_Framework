"""Streaming dual-CNN feature extraction and artifact validation for EXP05."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import platform
import time
from typing import Any, Iterable, Mapping

import numpy as np

from src.feature_extraction.artifacts import EXP05Artifacts
from src.feature_extraction.config import EXP05Config
from src.training.project_structure import DatasetValidationReport, ValidatedSplit


LOGGER = logging.getLogger(__name__)
EXPECTED_DIMENSIONS = {"resnet50": 2048, "densenet121": 1024}
SPLIT_NAMES = ("train", "validation", "test")


class FeatureValidationError(ValueError):
    """Raised when extractor output violates EXP05's feature contract."""


@dataclass(frozen=True)
class ExtractionSummary:
    """Counts and elapsed time from a successful dual-CNN extraction run."""

    sample_counts: Mapping[str, int]
    elapsed_seconds: float


def _as_numpy(value: Any) -> np.ndarray:
    """Convert eager TensorFlow output or an array-like result to float32 NumPy."""

    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float32)


def _stream_model_features(
    model: Any,
    dataset: Any,
    output_path: Path,
    expected_samples: int,
    expected_dimension: int,
    model_name: str,
) -> Path:
    """Run ordered inference one batch at a time into a preallocated ``.npy`` file."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=(expected_samples, expected_dimension),
    )
    offset = 0
    for batch_images, _ in dataset:
        features = _as_numpy(model(batch_images, training=False))
        if features.ndim != 2 or features.shape[1] != expected_dimension:
            raise FeatureValidationError(
                f"{model_name} produced {features.shape}; expected batches shaped "
                f"(N, {expected_dimension})."
            )
        next_offset = offset + features.shape[0]
        if next_offset > expected_samples:
            raise FeatureValidationError(
                f"{model_name} emitted more than the expected {expected_samples} samples."
            )
        if not np.isfinite(features).all():
            raise FeatureValidationError(f"{model_name} emitted NaN or infinity values.")
        matrix[offset:next_offset] = features
        offset = next_offset
    matrix.flush()
    del matrix
    if offset != expected_samples:
        raise FeatureValidationError(
            f"{model_name} emitted {offset} samples; expected {expected_samples}."
        )
    return output_path


def _write_fused_features(
    resnet_path: Path,
    densenet_path: Path,
    raw_path: Path,
    l2_path: Path,
    sample_count: int,
    chunk_size: int = 256,
) -> None:
    """Concatenate and L2-normalize only small feature chunks at a time."""

    resnet = np.load(resnet_path, mmap_mode="r")
    densenet = np.load(densenet_path, mmap_mode="r")
    if resnet.shape != (sample_count, EXPECTED_DIMENSIONS["resnet50"]):
        raise FeatureValidationError(f"Invalid ResNet50 matrix shape: {resnet.shape}.")
    if densenet.shape != (sample_count, EXPECTED_DIMENSIONS["densenet121"]):
        raise FeatureValidationError(f"Invalid DenseNet121 matrix shape: {densenet.shape}.")
    raw = np.lib.format.open_memmap(
        raw_path,
        mode="w+",
        dtype=np.float32,
        shape=(sample_count, 3072),
    )
    normalized = np.lib.format.open_memmap(
        l2_path, mode="w+", dtype=np.float32, shape=(sample_count, 3072)
    )
    for start in range(0, sample_count, chunk_size):
        stop = min(start + chunk_size, sample_count)
        fused = np.concatenate((resnet[start:stop], densenet[start:stop]), axis=1)
        norms = np.linalg.norm(fused, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise FeatureValidationError("A concatenated feature vector has zero L2 norm.")
        raw[start:stop] = fused
        normalized[start:stop] = fused / norms
    raw.flush()
    normalized.flush()


def _save_labels_and_ids(split: ValidatedSplit, split_name: str, artifacts: EXP05Artifacts) -> None:
    """Persist source-manifest labels and image IDs in the exact validated order."""

    np.save(artifacts.labels_path(split_name), np.asarray(split.labels, dtype=np.int32))
    with artifacts.ids_path(split_name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id"])
        writer.writerows([[image_path.stem] for image_path in split.image_paths])


def _statistics(path: Path, chunk_size: int = 256) -> dict[str, float]:
    """Calculate global statistics incrementally from a memory-mapped matrix."""

    matrix = np.load(path, mmap_mode="r")
    values = 0
    total = 0.0
    squared_total = 0.0
    minimum = float("inf")
    maximum = float("-inf")
    zeros = 0
    norm_total = 0.0
    for start in range(0, len(matrix), chunk_size):
        chunk = np.asarray(matrix[start:start + chunk_size], dtype=np.float64)
        values += chunk.size
        total += float(chunk.sum())
        squared_total += float(np.square(chunk).sum())
        minimum = min(minimum, float(chunk.min()))
        maximum = max(maximum, float(chunk.max()))
        zeros += int(np.count_nonzero(chunk == 0.0))
        norm_total += float(np.linalg.norm(chunk, axis=1).sum())
    mean = total / values
    variance = max(squared_total / values - mean**2, 0.0)
    return {
        "mean": mean,
        "standard_deviation": float(np.sqrt(variance)),
        "minimum": minimum,
        "maximum": maximum,
        "sparsity": zeros / values,
        "average_l2_norm": norm_total / matrix.shape[0],
    }


def _matrix_validation(path: Path, expected_shape: tuple[int, int]) -> dict[str, object]:
    """Inspect one saved matrix without materializing it in memory."""

    matrix = np.load(path, mmap_mode="r")
    if matrix.shape != expected_shape:
        raise FeatureValidationError(
            f"{path.name} has shape {matrix.shape}; expected {expected_shape}."
        )
    nan_count = 0
    inf_count = 0
    l2_deviation = 0.0
    for start in range(0, len(matrix), 256):
        chunk = matrix[start:start + 256]
        nan_count += int(np.isnan(chunk).sum())
        inf_count += int(np.isinf(chunk).sum())
        if expected_shape[1] == 3072 and path.name.endswith("_l2.npy"):
            deviation = float(np.max(np.abs(np.linalg.norm(chunk, axis=1) - 1.0)))
            l2_deviation = max(l2_deviation, deviation)
    if nan_count or inf_count:
        raise FeatureValidationError(f"{path.name} contains NaN or infinity values.")
    return {
        "shape": list(matrix.shape),
        "dtype": str(matrix.dtype),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "max_l2_norm_deviation": l2_deviation,
    }


def _write_json(payload: Mapping[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_output_readme(artifacts: EXP05Artifacts) -> None:
    """Describe every EXP05 artifact for downstream Milestone 6 users."""

    artifacts.output_readme_path.write_text(
        "# EXP05 Feature Artifacts\n\n"
        "## Feature matrices\n\n"
        "- `features/resnet50/{train,validation,test}_features.npy`: ordered float32 "
        "2,048-dimensional ResNet50 GAP vectors.\n"
        "- `features/densenet121/{train,validation,test}_features.npy`: ordered float32 "
        "1,024-dimensional DenseNet121 GAP vectors.\n"
        "- `features/fused/{train,validation,test}_features_raw.npy`: raw 3,072-dimensional "
        "concatenations.\n"
        "- `features/fused/{train,validation,test}_features_l2.npy`: the corresponding "
        "post-concatenation L2-normalized vectors for Milestone 6.\n\n"
        "## Alignment and provenance\n\n"
        "- `labels/{train,validation,test}_labels.npy` and `ids/{train,validation,test}_ids.csv` "
        "share the exact feature-row order.\n"
        "- `reports/feature_metadata.json`, `feature_statistics.json`, "
        "`feature_validation.json`, and `checksums.json` document provenance and integrity.\n"
        "- `config.yaml` is the exact run configuration, `logs/feature_extraction.log` is the "
        "run log, and `cache` holds the reusable ordered tf.data cache.\n",
        encoding="utf-8",
    )


def _keras_version(tensorflow: Any) -> str:
    """Return the Keras package version across supported TensorFlow releases."""

    version = getattr(tensorflow.keras, "__version__", None)
    if version is not None:
        return str(version)
    version_function = getattr(tensorflow.keras, "version", None)
    return str(version_function()) if callable(version_function) else "unknown"


def extract_all_features(
    models: Mapping[str, Any],
    datasets: Mapping[str, Any],
    report: DatasetValidationReport,
    config: EXP05Config,
    artifacts: EXP05Artifacts,
    tensorflow: Any,
    started_at: datetime,
) -> ExtractionSummary:
    """Stream every split through saved extractors and write all EXP05 artifacts."""

    started_clock = time.perf_counter()
    split_sources = {
        "train": report.splits["train"],
        "validation": report.splits["valid"],
        "test": report.splits["test"],
    }
    sample_counts: dict[str, int] = {}
    validation: dict[str, object] = {
        "loaded_model_paths": {
            "resnet50": str(config.resnet50_model_path),
            "densenet121": str(config.densenet121_model_path),
        },
        "splits": {},
    }
    statistics: dict[str, object] = {}
    for split_name in SPLIT_NAMES:
        source = split_sources[split_name]
        count = source.record_count
        sample_counts[split_name] = count
        for backbone, dimension in EXPECTED_DIMENSIONS.items():
            _stream_model_features(
                models[backbone],
                datasets[split_name],
                artifacts.backbone_path(backbone, split_name),
                count,
                dimension,
                backbone,
            )
        _write_fused_features(
            artifacts.backbone_path("resnet50", split_name),
            artifacts.backbone_path("densenet121", split_name),
            artifacts.fused_path(split_name, normalized=False),
            artifacts.fused_path(split_name, normalized=True), count,
        )
        _save_labels_and_ids(source, split_name, artifacts)
        validation["splits"][split_name] = {
            "sample_count": count,
            "label_count": len(source.labels),
            "image_id_count": len(source.image_paths),
            "resnet50": _matrix_validation(
                artifacts.backbone_path("resnet50", split_name),
                (count, 2048),
            ),
            "densenet121": _matrix_validation(
                artifacts.backbone_path("densenet121", split_name),
                (count, 1024),
            ),
            "fused_raw": _matrix_validation(artifacts.fused_path(split_name, False), (count, 3072)),
            "fused_l2": _matrix_validation(artifacts.fused_path(split_name, True), (count, 3072)),
        }
        statistics[split_name] = {
            "resnet50": _statistics(artifacts.backbone_path("resnet50", split_name)),
            "densenet121": _statistics(artifacts.backbone_path("densenet121", split_name)),
            "fused_raw": _statistics(artifacts.fused_path(split_name, False)),
            "fused_l2": _statistics(artifacts.fused_path(split_name, True)),
        }
    elapsed_seconds = time.perf_counter() - started_clock
    metadata = {
        "resnet50_feature_dimension": 2048, "densenet121_feature_dimension": 1024,
        "combined_feature_dimension": 3072, "normalization": "L2 after concatenation",
        "dataset_sizes": sample_counts, "tensorflow_version": tensorflow.__version__,
        "keras_version": _keras_version(tensorflow),
        "numpy_version": np.__version__, "python_version": platform.python_version(),
        "feature_dtype": "float32", "extraction_timestamp_utc": started_at.isoformat(),
        "source_checkpoints": {
            "resnet50": str(config.resnet50_model_path),
            "densenet121": str(config.densenet121_model_path),
        },
        "extraction_duration_seconds": elapsed_seconds,
    }
    _write_json(metadata, artifacts.metadata_path)
    _write_json(statistics, artifacts.statistics_path)
    _write_json(validation, artifacts.validation_path)
    _write_output_readme(artifacts)
    return ExtractionSummary(sample_counts=sample_counts, elapsed_seconds=elapsed_seconds)


def write_checksums(artifacts: EXP05Artifacts) -> None:
    """Hash every generated artifact except this self-referential checksum file."""

    paths: Iterable[Path] = sorted(
        path
        for path in artifacts.root.rglob("*")
        if path.is_file() and path != artifacts.checksums_path
    )
    checksums = {
        str(path.relative_to(artifacts.root)): _checksum(path)
        for path in paths
    }
    _write_json(checksums, artifacts.checksums_path)


__all__ = [
    "EXPECTED_DIMENSIONS",
    "ExtractionSummary",
    "FeatureValidationError",
    "extract_all_features",
    "write_checksums",
]
