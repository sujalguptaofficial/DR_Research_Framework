"""Validated deterministic SMOTEENN processing of canonical EXP05 features."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import time
from typing import Any, Mapping

import imblearn
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import EditedNearestNeighbours
import numpy as np
import sklearn

from src.feature_balancing.artifacts import EXP06Artifacts
from src.feature_balancing.config import EXP06Config
from src.training.reporting import write_json


class BalanceValidationError(ValueError):
    """Raised when EXP05 input or EXP06 output violates the feature contract."""


@dataclass(frozen=True)
class BalanceResult:
    features: np.ndarray
    labels: np.ndarray
    before: dict[int, int]
    after_smote: dict[int, int]
    after_enn: dict[int, int]
    k_neighbors: int
    bootstrap_classes: dict[int, int]
    elapsed_seconds: float


def _counts(labels: np.ndarray) -> dict[int, int]:
    return {int(key): int(value) for key, value in sorted(Counter(labels.tolist()).items())}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inputs(config: EXP06Config) -> dict[str, Any]:
    """Validate the six canonical EXP05 arrays without running SMOTEENN."""
    arrays: dict[str, np.ndarray] = {}
    for name, path in config.inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required EXP05 artifact is missing: {path}")
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    train = arrays["train_features"]
    dimension = train.shape[1] if train.ndim == 2 else -1
    checks: dict[str, Any] = {"feature_dimension": dimension, "artifacts": {}}
    for split in ("train", "validation", "test"):
        features = arrays[f"{split}_features"]
        labels = arrays[f"{split}_labels"]
        if features.ndim != 2 or features.dtype != np.float32:
            raise BalanceValidationError(f"{split} features must be a two-dimensional float32 matrix.")
        if features.shape[1] != dimension or not np.isfinite(features).all():
            raise BalanceValidationError(f"{split} features have invalid dimensions or non-finite values.")
        if labels.ndim != 1 or len(labels) != len(features) or not np.issubdtype(labels.dtype, np.integer):
            raise BalanceValidationError(f"{split} labels must be aligned one-dimensional integer values.")
        checks["artifacts"][split] = {
            "feature_shape": list(features.shape), "feature_dtype": str(features.dtype),
            "label_shape": list(labels.shape), "label_dtype": str(labels.dtype),
            "class_distribution": _counts(np.asarray(labels)),
        }
    checks["validation_sha256"] = _sha256(config.inputs["validation_features"])
    checks["test_sha256"] = _sha256(config.inputs["test_features"])
    return checks


def adaptive_k_neighbors(labels: np.ndarray) -> tuple[int, dict[int, int]]:
    """Choose SMOTE's valid neighbor count, safely handling singleton classes."""
    counts = _counts(labels)
    if len(counts) < 2:
        raise BalanceValidationError("SMOTEENN requires at least two represented classes.")
    singleton = {label: 2 for label, count in counts.items() if count == 1}
    smallest = min(max(count, 2) for count in counts.values())
    return max(1, min(5, smallest - 1)), singleton


def balance_training_features(features: np.ndarray, labels: np.ndarray, seed: int) -> BalanceResult:
    """Run deterministic bootstrap-if-needed, SMOTE, then ENN on training data only."""
    if features.dtype != np.float32:
        features = np.asarray(features, dtype=np.float32)
    if not np.isfinite(features).all():
        raise BalanceValidationError("Training features contain NaN or infinity values.")
    labels = np.asarray(labels, dtype=np.int32)
    before = _counts(labels)
    k_neighbors, singleton = adaptive_k_neighbors(labels)
    started = time.perf_counter()
    source_features, source_labels = features, labels
    if singleton:
        source_features, source_labels = RandomOverSampler(
            sampling_strategy=singleton,
            random_state=seed,
        ).fit_resample(source_features, source_labels)
    smote_features, smote_labels = SMOTE(
        sampling_strategy="not majority",
        k_neighbors=k_neighbors,
        random_state=seed,
    ).fit_resample(source_features, source_labels)
    after_smote = _counts(smote_labels)
    balanced_features, balanced_labels = EditedNearestNeighbours(
        n_neighbors=3,
        kind_sel="all",
    ).fit_resample(smote_features, smote_labels)
    balanced_features = np.ascontiguousarray(balanced_features, dtype=np.float32)
    balanced_labels = np.ascontiguousarray(balanced_labels, dtype=np.int32)
    if len(balanced_features) != len(balanced_labels) or balanced_features.shape[1] != features.shape[1]:
        raise BalanceValidationError("SMOTEENN returned inconsistent feature and label shapes.")
    if not np.isfinite(balanced_features).all():
        raise BalanceValidationError("SMOTEENN output contains NaN or infinity values.")
    return BalanceResult(
        balanced_features, balanced_labels, before, after_smote, _counts(balanced_labels),
        k_neighbors, singleton, time.perf_counter() - started,
    )


def _ratio(counts: Mapping[int, int]) -> float:
    values = list(counts.values())
    return min(values) / max(values)


def _git_value(arguments: list[str]) -> str:
    try:
        return subprocess.run(arguments, text=True, capture_output=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def save_reports(
    result: BalanceResult,
    config: EXP06Config,
    artifacts: EXP06Artifacts,
    input_checks: Mapping[str, Any],
) -> None:
    """Save all EXP06 reports and prove EXP05 validation/test files were unchanged."""
    np.save(artifacts.features / "balanced_train_features.npy", result.features)
    np.save(artifacts.features / "balanced_train_labels.npy", result.labels)
    after_hashes = {
        "validation_sha256_after": _sha256(config.inputs["validation_features"]),
        "test_sha256_after": _sha256(config.inputs["test_features"]),
    }
    integrity = {
        "validation_sha256_before": input_checks["validation_sha256"],
        "test_sha256_before": input_checks["test_sha256"], **after_hashes,
        "validation_unchanged": input_checks["validation_sha256"] == after_hashes["validation_sha256_after"],
        "test_unchanged": input_checks["test_sha256"] == after_hashes["test_sha256_after"],
    }
    if not integrity["validation_unchanged"] or not integrity["test_unchanged"]:
        raise BalanceValidationError("An EXP05 validation or test feature file changed during EXP06.")
    added = sum(result.after_smote.values()) - sum(result.before.values())
    removed = sum(result.after_smote.values()) - sum(result.after_enn.values())
    statistics = {
        "original_class_counts": result.before, "balanced_class_counts": result.after_enn,
        "oversampling_ratio": sum(result.after_smote.values()) / sum(result.before.values()),
        "enn_cleaning_ratio": sum(result.after_enn.values()) / sum(result.after_smote.values()),
        "samples_added": added, "samples_removed": removed,
        "minority_to_majority_before": _ratio(result.before),
        "minority_to_majority_after": _ratio(result.after_enn),
        "feature_dimension": int(result.features.shape[1]), "feature_dtype": str(result.features.dtype),
    }
    feature_validation = {
        "input": input_checks["artifacts"],
        "balanced_feature_shape": list(result.features.shape),
        "balanced_label_shape": list(result.labels.shape),
        "balanced_feature_dtype": str(result.features.dtype),
        "balanced_nan_count": int(np.isnan(result.features).sum()),
        "balanced_inf_count": int(np.isinf(result.features).sum()),
        "balanced_class_distribution": result.after_enn,
    }
    parameters = {
        "smote": {"sampling_strategy": "not majority", "k_neighbors": result.k_neighbors, "random_state": config.seed},
        "enn": {"n_neighbors": 3, "kind_sel": "all"},
        "singleton_bootstrap": result.bootstrap_classes,
        "imbalanced_learn_version": imblearn.__version__, "scikit_learn_version": sklearn.__version__,
    }
    log = {"original_samples": sum(result.before.values()), "balanced_samples": len(result.labels), "class_distribution_before": result.before, "class_distribution_after": result.after_enn, "smote_neighbors": result.k_neighbors, "enn_strategy": "all", "random_seed": config.seed, "feature_dimension": int(result.features.shape[1]), "dtype": str(result.features.dtype), "execution_time": result.elapsed_seconds, "creation_timestamp": datetime.now(timezone.utc).isoformat(), "python_version": platform.python_version(), "imbalanced_learn_version": imblearn.__version__, "numpy_version": np.__version__}
    performance = {"runtime_seconds": result.elapsed_seconds, "throughput_samples_per_second": len(result.labels) / result.elapsed_seconds, "peak_ram_ru_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    environment = {"operating_system": platform.platform(), "python_version": platform.python_version(), "numpy_version": np.__version__, "scikit_learn_version": sklearn.__version__, "imbalanced_learn_version": imblearn.__version__, "tensorflow_version": _tensorflow_version(), "git_commit": _git_value(["git", "rev-parse", "HEAD"]), "git_branch": _git_value(["git", "branch", "--show-current"])}
    reports = {"balance_statistics.json": statistics, "distribution_statistics.json": {"before": result.before, "after_smote": result.after_smote, "after_enn": result.after_enn}, "feature_validation.json": feature_validation, "integrity_report.json": integrity, "performance_statistics.json": performance, "environment.json": environment, "smoteenn_parameters.json": parameters, "smoteenn_log.json": log}
    for name, payload in reports.items():
        write_json(payload, artifacts.reports / name)
    with (artifacts.reports / "class_transition_matrix.csv").open("w", encoding="utf-8") as stream:
        stream.write("class,before,after_smote,after_enn\n")
        for label in sorted(result.after_smote):
            stream.write(f"{label},{result.before.get(label, 0)},{result.after_smote.get(label, 0)},{result.after_enn.get(label, 0)}\n")


def _tensorflow_version() -> str:
    try:
        import tensorflow as tensorflow
        return str(tensorflow.__version__)
    except ImportError:
        return "unavailable"


__all__ = ["BalanceResult", "BalanceValidationError", "adaptive_k_neighbors", "balance_training_features", "save_reports", "validate_inputs"]
