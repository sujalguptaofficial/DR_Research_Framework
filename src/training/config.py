"""Typed, validated configuration loading for EXP04 Milestone 2.

The project keeps operational choices in ``configs/exp04_training.yaml``.
This module turns that YAML document into small immutable Python objects so a
misspelled key or unsafe path fails before a long training run begins.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigurationError(ValueError):
    """Raised when the EXP04 YAML configuration is incomplete or invalid."""


@dataclass(frozen=True)
class DataPaths:
    """Absolute locations of metadata, EXP03 arrays, and EXP04 outputs."""

    train_csv: Path
    valid_csv: Path
    test_csv: Path
    train_normalized: Path
    valid_normalized: Path
    test_normalized: Path
    output_dir: Path


@dataclass(frozen=True)
class DataConfig:
    """Properties shared by every EXP04 split."""

    paths: DataPaths
    id_column: str
    label_column: str
    image_shape: tuple[int, int, int]
    image_dtype: str
    num_classes: int
    validate_array_contents: bool


@dataclass(frozen=True)
class ShuffleConfig:
    """Controls the training-only record-order randomization."""

    enabled: bool
    buffer_size: int
    reshuffle_each_iteration: bool


@dataclass(frozen=True)
class CacheConfig:
    """Controls caching of loaded, pre-augmentation image tensors."""

    enabled: bool
    directory: Path


@dataclass(frozen=True)
class PipelineConfig:
    """TensorFlow ``tf.data`` performance and label settings."""

    batch_size: int
    label_mode: str
    deterministic: bool
    shuffle: ShuffleConfig
    cache: CacheConfig
    drop_remainder_train: bool


@dataclass(frozen=True)
class AugmentationConfig:
    """Conservative, training-only Albumentations settings for fundus images."""

    enabled: bool
    horizontal_flip_probability: float
    rotation_limit_degrees: int
    rotation_probability: float
    brightness_limit: float
    contrast_limit: float
    brightness_contrast_probability: float


@dataclass(frozen=True)
class EXP04Config:
    """Complete immutable configuration consumed by EXP04 Milestone 2."""

    project_root: Path
    config_path: Path
    experiment_name: str
    milestone: int
    seed: int
    data: DataConfig
    pipeline: PipelineConfig
    augmentation: AugmentationConfig


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    """Return a YAML mapping or raise a clear configuration error."""

    if not isinstance(value, Mapping):
        raise ConfigurationError(f"'{name}' must be a YAML mapping.")
    return value


def _require_key(mapping: Mapping[str, Any], key: str, section: str) -> Any:
    """Read one required key while identifying the precise YAML location."""

    if key not in mapping:
        raise ConfigurationError(f"Missing '{section}.{key}' in the YAML file.")
    return mapping[key]


def _resolve_project_path(
    project_root: Path,
    raw_path: Any,
    field_name: str,
) -> Path:
    """Resolve a relative YAML path and prevent it escaping the repository."""

    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ConfigurationError(f"'{field_name}' must be a non-empty path string.")

    candidate = (project_root / raw_path).resolve()
    try:
        candidate.relative_to(project_root)
    except ValueError as error:
        raise ConfigurationError(
            f"'{field_name}' must stay inside the project root: {raw_path}"
        ) from error
    return candidate


def _as_probability(value: Any, field_name: str) -> float:
    """Validate a probability in the inclusive range from zero to one."""

    try:
        probability = float(value)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"'{field_name}' must be a number.") from error
    if not 0.0 <= probability <= 1.0:
        raise ConfigurationError(f"'{field_name}' must be between 0 and 1.")
    return probability


def load_exp04_config(config_path: Path, project_root: Path) -> EXP04Config:
    """Load and validate the complete EXP04 YAML configuration.

    Parameters
    ----------
    config_path:
        YAML file containing all EXP04 Milestone 2 settings.
    project_root:
        Repository root used to resolve the relative paths in YAML.

    Returns
    -------
    EXP04Config
        Immutable, type-checked configuration ready for validation and loading.
    """

    config_path = Path(config_path).resolve()
    project_root = Path(project_root).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"EXP04 configuration was not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as stream:
        raw_config = yaml.safe_load(stream) or {}

    root = _require_mapping(raw_config, "root")
    experiment = _require_mapping(_require_key(root, "experiment", "root"), "experiment")
    data = _require_mapping(_require_key(root, "data", "root"), "data")
    pipeline = _require_mapping(_require_key(root, "pipeline", "root"), "pipeline")
    augmentation = _require_mapping(
        _require_key(root, "augmentation", "root"), "augmentation"
    )
    paths = _require_mapping(_require_key(data, "paths", "data"), "data.paths")

    image_shape_raw = _require_key(data, "image_shape", "data")
    if (
        not isinstance(image_shape_raw, list)
        or len(image_shape_raw) != 3
        or any(not isinstance(value, int) or value <= 0 for value in image_shape_raw)
    ):
        raise ConfigurationError("'data.image_shape' must be three positive integers.")
    image_shape = tuple(image_shape_raw)

    num_classes = _require_key(data, "num_classes", "data")
    batch_size = _require_key(pipeline, "batch_size", "pipeline")
    if not isinstance(num_classes, int) or num_classes < 2:
        raise ConfigurationError("'data.num_classes' must be an integer of at least 2.")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ConfigurationError("'pipeline.batch_size' must be a positive integer.")

    shuffle = _require_mapping(_require_key(pipeline, "shuffle", "pipeline"), "shuffle")
    cache = _require_mapping(_require_key(pipeline, "cache", "pipeline"), "cache")
    shuffle_buffer = _require_key(shuffle, "buffer_size", "pipeline.shuffle")
    if not isinstance(shuffle_buffer, int) or shuffle_buffer <= 0:
        raise ConfigurationError(
            "'pipeline.shuffle.buffer_size' must be a positive integer."
        )

    label_mode = _require_key(pipeline, "label_mode", "pipeline")
    if label_mode not in {"one_hot", "sparse"}:
        raise ConfigurationError("'pipeline.label_mode' must be 'one_hot' or 'sparse'.")

    return EXP04Config(
        project_root=project_root,
        config_path=config_path,
        experiment_name=str(_require_key(experiment, "name", "experiment")),
        milestone=int(_require_key(experiment, "milestone", "experiment")),
        seed=int(_require_key(experiment, "seed", "experiment")),
        data=DataConfig(
            paths=DataPaths(
                train_csv=_resolve_project_path(
                    project_root,
                    _require_key(paths, "train_csv", "data.paths"),
                    "data.paths.train_csv",
                ),
                valid_csv=_resolve_project_path(
                    project_root,
                    _require_key(paths, "valid_csv", "data.paths"),
                    "data.paths.valid_csv",
                ),
                test_csv=_resolve_project_path(
                    project_root,
                    _require_key(paths, "test_csv", "data.paths"),
                    "data.paths.test_csv",
                ),
                train_normalized=_resolve_project_path(
                    project_root,
                    _require_key(paths, "train_normalized", "data.paths"),
                    "data.paths.train_normalized",
                ),
                valid_normalized=_resolve_project_path(
                    project_root,
                    _require_key(paths, "valid_normalized", "data.paths"),
                    "data.paths.valid_normalized",
                ),
                test_normalized=_resolve_project_path(
                    project_root,
                    _require_key(paths, "test_normalized", "data.paths"),
                    "data.paths.test_normalized",
                ),
                output_dir=_resolve_project_path(
                    project_root,
                    _require_key(paths, "output_dir", "data.paths"),
                    "data.paths.output_dir",
                ),
            ),
            id_column=str(_require_key(data, "id_column", "data")),
            label_column=str(_require_key(data, "label_column", "data")),
            image_shape=image_shape,
            image_dtype=str(_require_key(data, "image_dtype", "data")),
            num_classes=num_classes,
            validate_array_contents=bool(
                _require_key(data, "validate_array_contents", "data")
            ),
        ),
        pipeline=PipelineConfig(
            batch_size=batch_size,
            label_mode=label_mode,
            deterministic=bool(_require_key(pipeline, "deterministic", "pipeline")),
            shuffle=ShuffleConfig(
                enabled=bool(_require_key(shuffle, "enabled", "pipeline.shuffle")),
                buffer_size=shuffle_buffer,
                reshuffle_each_iteration=bool(
                    _require_key(
                        shuffle,
                        "reshuffle_each_iteration",
                        "pipeline.shuffle",
                    )
                ),
            ),
            cache=CacheConfig(
                enabled=bool(_require_key(cache, "enabled", "pipeline.cache")),
                directory=_resolve_project_path(
                    project_root,
                    _require_key(cache, "directory", "pipeline.cache"),
                    "pipeline.cache.directory",
                ),
            ),
            drop_remainder_train=bool(
                _require_key(pipeline, "drop_remainder_train", "pipeline")
            ),
        ),
        augmentation=AugmentationConfig(
            enabled=bool(_require_key(augmentation, "enabled", "augmentation")),
            horizontal_flip_probability=_as_probability(
                _require_key(
                    augmentation,
                    "horizontal_flip_probability",
                    "augmentation",
                ),
                "augmentation.horizontal_flip_probability",
            ),
            rotation_limit_degrees=int(
                _require_key(augmentation, "rotation_limit_degrees", "augmentation")
            ),
            rotation_probability=_as_probability(
                _require_key(augmentation, "rotation_probability", "augmentation"),
                "augmentation.rotation_probability",
            ),
            brightness_limit=_as_probability(
                _require_key(augmentation, "brightness_limit", "augmentation"),
                "augmentation.brightness_limit",
            ),
            contrast_limit=_as_probability(
                _require_key(augmentation, "contrast_limit", "augmentation"),
                "augmentation.contrast_limit",
            ),
            brightness_contrast_probability=_as_probability(
                _require_key(
                    augmentation,
                    "brightness_contrast_probability",
                    "augmentation",
                ),
                "augmentation.brightness_contrast_probability",
            ),
        ),
    )


__all__ = [
    "AugmentationConfig",
    "CacheConfig",
    "ConfigurationError",
    "DataConfig",
    "DataPaths",
    "EXP04Config",
    "PipelineConfig",
    "ShuffleConfig",
    "load_exp04_config",
]
