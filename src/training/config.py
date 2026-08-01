"""Typed, validated configuration loading for EXP04 Milestones 2 and 3."""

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
class ModelConfig:
    """Architecture-independent classifier-head and loss settings."""

    architecture: str
    weights: str | None
    dense_units: int
    dropout_rate: float
    activation: str
    classifier_activation: str
    loss: str
    metrics: tuple[str, ...]


@dataclass(frozen=True)
class TrainingPhaseConfig:
    """Epoch count and Adam learning rate for one training phase."""

    epochs: int
    learning_rate: float


@dataclass(frozen=True)
class FineTuningConfig(TrainingPhaseConfig):
    """Fine-tuning settings applied after reloading the warm-up checkpoint."""

    enabled: bool
    unfreeze_layers: int
    freeze_batch_normalization: bool


@dataclass(frozen=True)
class EarlyStoppingConfig:
    """Configuration for Keras ``EarlyStopping``."""

    enabled: bool
    monitor: str
    mode: str
    patience: int
    min_delta: float
    restore_best_weights: bool
    start_from_epoch: int
    verbose: int


@dataclass(frozen=True)
class ReduceLearningRateConfig:
    """Configuration for Keras ``ReduceLROnPlateau``."""

    enabled: bool
    monitor: str
    mode: str
    factor: float
    patience: int
    min_delta: float
    cooldown: int
    min_learning_rate: float
    verbose: int


@dataclass(frozen=True)
class CheckpointConfig:
    """Configuration for the mandatory best-model checkpoint."""

    monitor: str
    mode: str
    verbose: int
    save_best_only: bool
    save_weights_only: bool
    save_freq: str | int


@dataclass(frozen=True)
class TensorBoardConfig:
    """Configuration for TensorBoard event logging."""

    enabled: bool
    histogram_freq: int
    write_graph: bool
    update_freq: str | int
    profile_batch: int


@dataclass(frozen=True)
class CallbackConfig:
    """All Keras callback settings kept in one configuration section."""

    early_stopping: EarlyStoppingConfig
    reduce_lr_on_plateau: ReduceLearningRateConfig
    checkpoint: CheckpointConfig
    csv_separator: str
    tensorboard: TensorBoardConfig


@dataclass(frozen=True)
class ReproducibilityConfig:
    """Runtime settings controlling repeatability and numeric precision."""

    enable_op_determinism: bool
    mixed_precision: bool


@dataclass(frozen=True)
class TrainingConfig:
    """Two-phase optimization, callback, and runtime settings."""

    verbose: int
    warmup: TrainingPhaseConfig
    fine_tuning: FineTuningConfig
    callbacks: CallbackConfig
    reproducibility: ReproducibilityConfig


@dataclass(frozen=True)
class EXP04Config:
    """Complete immutable configuration consumed by EXP04."""

    project_root: Path
    config_path: Path
    experiment_name: str
    milestone: int
    seed: int
    data: DataConfig
    pipeline: PipelineConfig
    augmentation: AugmentationConfig
    model: ModelConfig
    training: TrainingConfig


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


def _as_bool(value: Any, field_name: str) -> bool:
    """Accept only actual YAML booleans; quoted strings would be ambiguous."""

    if not isinstance(value, bool):
        raise ConfigurationError(f"'{field_name}' must be true or false.")
    return value


def _as_int(value: Any, field_name: str, minimum: int = 0) -> int:
    """Validate an integer whose lower bound is explicit at the call site."""

    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ConfigurationError(f"'{field_name}' must be an integer >= {minimum}.")
    return value


def _as_float(value: Any, field_name: str, minimum: float = 0.0) -> float:
    """Validate a numeric YAML value and return its float representation."""

    if isinstance(value, bool):
        raise ConfigurationError(f"'{field_name}' must be a number.")
    try:
        converted = float(value)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"'{field_name}' must be a number.") from error
    if converted < minimum:
        raise ConfigurationError(f"'{field_name}' must be >= {minimum}.")
    return converted


def _as_probability(value: Any, field_name: str) -> float:
    """Validate a probability in the inclusive range from zero to one."""

    probability = _as_float(value, field_name)
    if probability > 1.0:
        raise ConfigurationError(f"'{field_name}' must be between 0 and 1.")
    return probability


def _as_mode(value: Any, field_name: str) -> str:
    """Validate Keras monitor direction values."""

    if value not in {"auto", "min", "max"}:
        raise ConfigurationError(f"'{field_name}' must be one of: auto, min, max.")
    return str(value)


def _resolve_project_path(project_root: Path, raw_path: Any, field_name: str) -> Path:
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


def _load_paths(data: Mapping[str, Any], project_root: Path) -> DataPaths:
    """Resolve the central data and output paths from the YAML mapping."""

    paths = _require_mapping(_require_key(data, "paths", "data"), "data.paths")
    resolved = {
        key: _resolve_project_path(
            project_root,
            _require_key(paths, key, "data.paths"),
            f"data.paths.{key}",
        )
        for key in (
            "train_csv", "valid_csv", "test_csv", "train_normalized",
            "valid_normalized", "test_normalized", "output_dir",
        )
    }
    return DataPaths(**resolved)


def _load_data_config(data: Mapping[str, Any], project_root: Path) -> DataConfig:
    """Parse data shape, class-count, and validation controls."""

    image_shape_raw = _require_key(data, "image_shape", "data")
    if (
        not isinstance(image_shape_raw, list)
        or len(image_shape_raw) != 3
        or any(not isinstance(value, int) or value <= 0 for value in image_shape_raw)
    ):
        raise ConfigurationError("'data.image_shape' must be three positive integers.")
    return DataConfig(
        paths=_load_paths(data, project_root),
        id_column=str(_require_key(data, "id_column", "data")),
        label_column=str(_require_key(data, "label_column", "data")),
        image_shape=tuple(image_shape_raw),
        image_dtype=str(_require_key(data, "image_dtype", "data")),
        num_classes=_as_int(_require_key(data, "num_classes", "data"), "data.num_classes", 2),
        validate_array_contents=_as_bool(_require_key(data, "validate_array_contents", "data"), "data.validate_array_contents"),
    )


def _load_pipeline_config(pipeline: Mapping[str, Any], project_root: Path) -> PipelineConfig:
    """Parse the existing, shared Milestone 2 pipeline configuration."""

    shuffle = _require_mapping(_require_key(pipeline, "shuffle", "pipeline"), "shuffle")
    cache = _require_mapping(_require_key(pipeline, "cache", "pipeline"), "cache")
    label_mode = _require_key(pipeline, "label_mode", "pipeline")
    if label_mode not in {"one_hot", "sparse"}:
        raise ConfigurationError("'pipeline.label_mode' must be 'one_hot' or 'sparse'.")
    return PipelineConfig(
        batch_size=_as_int(_require_key(pipeline, "batch_size", "pipeline"), "pipeline.batch_size", 1),
        label_mode=str(label_mode),
        deterministic=_as_bool(_require_key(pipeline, "deterministic", "pipeline"), "pipeline.deterministic"),
        shuffle=ShuffleConfig(
            enabled=_as_bool(_require_key(shuffle, "enabled", "pipeline.shuffle"), "pipeline.shuffle.enabled"),
            buffer_size=_as_int(_require_key(shuffle, "buffer_size", "pipeline.shuffle"), "pipeline.shuffle.buffer_size", 1),
            reshuffle_each_iteration=_as_bool(_require_key(shuffle, "reshuffle_each_iteration", "pipeline.shuffle"), "pipeline.shuffle.reshuffle_each_iteration"),
        ),
        cache=CacheConfig(
            enabled=_as_bool(_require_key(cache, "enabled", "pipeline.cache"), "pipeline.cache.enabled"),
            directory=_resolve_project_path(project_root, _require_key(cache, "directory", "pipeline.cache"), "pipeline.cache.directory"),
        ),
        drop_remainder_train=_as_bool(_require_key(pipeline, "drop_remainder_train", "pipeline"), "pipeline.drop_remainder_train"),
    )


def _load_augmentation_config(augmentation: Mapping[str, Any]) -> AugmentationConfig:
    """Parse conservative training-only image augmentation controls."""

    return AugmentationConfig(
        enabled=_as_bool(_require_key(augmentation, "enabled", "augmentation"), "augmentation.enabled"),
        horizontal_flip_probability=_as_probability(_require_key(augmentation, "horizontal_flip_probability", "augmentation"), "augmentation.horizontal_flip_probability"),
        rotation_limit_degrees=_as_int(_require_key(augmentation, "rotation_limit_degrees", "augmentation"), "augmentation.rotation_limit_degrees"),
        rotation_probability=_as_probability(_require_key(augmentation, "rotation_probability", "augmentation"), "augmentation.rotation_probability"),
        brightness_limit=_as_probability(_require_key(augmentation, "brightness_limit", "augmentation"), "augmentation.brightness_limit"),
        contrast_limit=_as_probability(_require_key(augmentation, "contrast_limit", "augmentation"), "augmentation.contrast_limit"),
        brightness_contrast_probability=_as_probability(_require_key(augmentation, "brightness_contrast_probability", "augmentation"), "augmentation.brightness_contrast_probability"),
    )


def _load_model_config(model: Mapping[str, Any]) -> ModelConfig:
    """Parse reusable CNN architecture and classifier-head settings."""

    metrics = _require_key(model, "metrics", "model")
    if not isinstance(metrics, list) or not metrics or not all(isinstance(item, str) for item in metrics):
        raise ConfigurationError("'model.metrics' must be a non-empty list of strings.")
    architecture = str(_require_key(model, "architecture", "model")).lower()
    if architecture not in {"resnet50", "densenet121", "efficientnetv2", "convnext", "swin"}:
        raise ConfigurationError(f"Unsupported model architecture: {architecture}")
    weights = _require_key(model, "weights", "model")
    if weights is not None and not isinstance(weights, str):
        raise ConfigurationError("'model.weights' must be a string or null.")
    return ModelConfig(
        architecture=architecture,
        weights=weights,
        dense_units=_as_int(_require_key(model, "dense_units", "model"), "model.dense_units", 1),
        dropout_rate=_as_probability(_require_key(model, "dropout_rate", "model"), "model.dropout_rate"),
        activation=str(_require_key(model, "activation", "model")),
        classifier_activation=str(_require_key(model, "classifier_activation", "model")),
        loss=str(_require_key(model, "loss", "model")),
        metrics=tuple(metrics),
    )


def _load_training_config(training: Mapping[str, Any]) -> TrainingConfig:
    """Parse the complete two-phase optimization and callback controls."""

    warmup = _require_mapping(_require_key(training, "warmup", "training"), "training.warmup")
    fine = _require_mapping(_require_key(training, "fine_tuning", "training"), "training.fine_tuning")
    callbacks = _require_mapping(_require_key(training, "callbacks", "training"), "training.callbacks")
    early = _require_mapping(_require_key(callbacks, "early_stopping", "training.callbacks"), "early_stopping")
    reduce = _require_mapping(_require_key(callbacks, "reduce_lr_on_plateau", "training.callbacks"), "reduce_lr_on_plateau")
    checkpoint = _require_mapping(_require_key(callbacks, "checkpoint", "training.callbacks"), "checkpoint")
    csv_logger = _require_mapping(_require_key(callbacks, "csv_logger", "training.callbacks"), "csv_logger")
    tensorboard = _require_mapping(_require_key(callbacks, "tensorboard", "training.callbacks"), "tensorboard")
    reproducibility = _require_mapping(_require_key(training, "reproducibility", "training"), "reproducibility")
    checkpoint_config = CheckpointConfig(
        monitor=str(_require_key(checkpoint, "monitor", "training.callbacks.checkpoint")),
        mode=_as_mode(_require_key(checkpoint, "mode", "training.callbacks.checkpoint"), "training.callbacks.checkpoint.mode"),
        verbose=_as_int(_require_key(checkpoint, "verbose", "training.callbacks.checkpoint"), "training.callbacks.checkpoint.verbose"),
        save_best_only=_as_bool(_require_key(checkpoint, "save_best_only", "training.callbacks.checkpoint"), "training.callbacks.checkpoint.save_best_only"),
        save_weights_only=_as_bool(_require_key(checkpoint, "save_weights_only", "training.callbacks.checkpoint"), "training.callbacks.checkpoint.save_weights_only"),
        save_freq=_require_key(checkpoint, "save_freq", "training.callbacks.checkpoint"),
    )
    if not checkpoint_config.save_best_only or checkpoint_config.save_weights_only:
        raise ConfigurationError("Milestone 3 requires a full-model, best-only checkpoint.")
    return TrainingConfig(
        verbose=_as_int(_require_key(training, "verbose", "training"), "training.verbose"),
        warmup=TrainingPhaseConfig(
            epochs=_as_int(_require_key(warmup, "epochs", "training.warmup"), "training.warmup.epochs", 1),
            learning_rate=_as_float(_require_key(warmup, "learning_rate", "training.warmup"), "training.warmup.learning_rate", 0.0),
        ),
        fine_tuning=FineTuningConfig(
            enabled=_as_bool(_require_key(fine, "enabled", "training.fine_tuning"), "training.fine_tuning.enabled"),
            epochs=_as_int(_require_key(fine, "epochs", "training.fine_tuning"), "training.fine_tuning.epochs", 0),
            learning_rate=_as_float(_require_key(fine, "learning_rate", "training.fine_tuning"), "training.fine_tuning.learning_rate", 0.0),
            unfreeze_layers=_as_int(_require_key(fine, "unfreeze_layers", "training.fine_tuning"), "training.fine_tuning.unfreeze_layers", 0),
            freeze_batch_normalization=_as_bool(_require_key(fine, "freeze_batch_normalization", "training.fine_tuning"), "training.fine_tuning.freeze_batch_normalization"),
        ),
        callbacks=CallbackConfig(
            early_stopping=EarlyStoppingConfig(
                enabled=_as_bool(_require_key(early, "enabled", "training.callbacks.early_stopping"), "training.callbacks.early_stopping.enabled"),
                monitor=str(_require_key(early, "monitor", "training.callbacks.early_stopping")),
                mode=_as_mode(_require_key(early, "mode", "training.callbacks.early_stopping"), "training.callbacks.early_stopping.mode"),
                patience=_as_int(_require_key(early, "patience", "training.callbacks.early_stopping"), "training.callbacks.early_stopping.patience"),
                min_delta=_as_float(_require_key(early, "min_delta", "training.callbacks.early_stopping"), "training.callbacks.early_stopping.min_delta"),
                restore_best_weights=_as_bool(_require_key(early, "restore_best_weights", "training.callbacks.early_stopping"), "training.callbacks.early_stopping.restore_best_weights"),
                start_from_epoch=_as_int(_require_key(early, "start_from_epoch", "training.callbacks.early_stopping"), "training.callbacks.early_stopping.start_from_epoch"),
                verbose=_as_int(_require_key(early, "verbose", "training.callbacks.early_stopping"), "training.callbacks.early_stopping.verbose"),
            ),
            reduce_lr_on_plateau=ReduceLearningRateConfig(
                enabled=_as_bool(_require_key(reduce, "enabled", "training.callbacks.reduce_lr_on_plateau"), "training.callbacks.reduce_lr_on_plateau.enabled"),
                monitor=str(_require_key(reduce, "monitor", "training.callbacks.reduce_lr_on_plateau")),
                mode=_as_mode(_require_key(reduce, "mode", "training.callbacks.reduce_lr_on_plateau"), "training.callbacks.reduce_lr_on_plateau.mode"),
                factor=_as_float(_require_key(reduce, "factor", "training.callbacks.reduce_lr_on_plateau"), "training.callbacks.reduce_lr_on_plateau.factor", 0.0),
                patience=_as_int(_require_key(reduce, "patience", "training.callbacks.reduce_lr_on_plateau"), "training.callbacks.reduce_lr_on_plateau.patience"),
                min_delta=_as_float(_require_key(reduce, "min_delta", "training.callbacks.reduce_lr_on_plateau"), "training.callbacks.reduce_lr_on_plateau.min_delta"),
                cooldown=_as_int(_require_key(reduce, "cooldown", "training.callbacks.reduce_lr_on_plateau"), "training.callbacks.reduce_lr_on_plateau.cooldown"),
                min_learning_rate=_as_float(_require_key(reduce, "min_learning_rate", "training.callbacks.reduce_lr_on_plateau"), "training.callbacks.reduce_lr_on_plateau.min_learning_rate", 0.0),
                verbose=_as_int(_require_key(reduce, "verbose", "training.callbacks.reduce_lr_on_plateau"), "training.callbacks.reduce_lr_on_plateau.verbose"),
            ),
            checkpoint=checkpoint_config,
            csv_separator=str(_require_key(csv_logger, "separator", "training.callbacks.csv_logger")),
            tensorboard=TensorBoardConfig(
                enabled=_as_bool(_require_key(tensorboard, "enabled", "training.callbacks.tensorboard"), "training.callbacks.tensorboard.enabled"),
                histogram_freq=_as_int(_require_key(tensorboard, "histogram_freq", "training.callbacks.tensorboard"), "training.callbacks.tensorboard.histogram_freq"),
                write_graph=_as_bool(_require_key(tensorboard, "write_graph", "training.callbacks.tensorboard"), "training.callbacks.tensorboard.write_graph"),
                update_freq=_require_key(tensorboard, "update_freq", "training.callbacks.tensorboard"),
                profile_batch=_as_int(_require_key(tensorboard, "profile_batch", "training.callbacks.tensorboard"), "training.callbacks.tensorboard.profile_batch"),
            ),
        ),
        reproducibility=ReproducibilityConfig(
            enable_op_determinism=_as_bool(_require_key(reproducibility, "enable_op_determinism", "training.reproducibility"), "training.reproducibility.enable_op_determinism"),
            mixed_precision=_as_bool(_require_key(reproducibility, "mixed_precision", "training.reproducibility"), "training.reproducibility.mixed_precision"),
        ),
    )


def load_exp04_config(config_path: Path, project_root: Path) -> EXP04Config:
    """Load and validate the full EXP04 configuration from YAML."""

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
    augmentation = _require_mapping(_require_key(root, "augmentation", "root"), "augmentation")
    model = _require_mapping(_require_key(root, "model", "root"), "model")
    training = _require_mapping(_require_key(root, "training", "root"), "training")
    return EXP04Config(
        project_root=project_root,
        config_path=config_path,
        experiment_name=str(_require_key(experiment, "name", "experiment")),
        milestone=_as_int(_require_key(experiment, "milestone", "experiment"), "experiment.milestone", 1),
        seed=_as_int(_require_key(experiment, "seed", "experiment"), "experiment.seed", 0),
        data=_load_data_config(data, project_root),
        pipeline=_load_pipeline_config(pipeline, project_root),
        augmentation=_load_augmentation_config(augmentation),
        model=_load_model_config(model),
        training=_load_training_config(training),
    )


__all__ = [
    "AugmentationConfig", "CacheConfig", "CallbackConfig", "CheckpointConfig",
    "ConfigurationError", "DataConfig", "DataPaths", "EarlyStoppingConfig",
    "EXP04Config", "FineTuningConfig", "ModelConfig", "PipelineConfig",
    "ReduceLearningRateConfig", "ReproducibilityConfig", "ShuffleConfig",
    "TensorBoardConfig", "TrainingConfig", "TrainingPhaseConfig",
    "load_exp04_config",
]
