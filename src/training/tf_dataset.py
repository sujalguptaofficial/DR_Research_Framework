"""TensorFlow ``tf.data`` construction for EXP04 Milestone 2.

The loader accepts only the manifests returned by ``validate_exp04_dataset``.
That design prevents callers from accidentally mixing a CSV from one split
with arrays from another split after validation has already succeeded.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.training.augmentation import FundusAugmenter
from src.training.config import EXP04Config
from src.training.project_structure import DatasetValidationReport, ValidatedSplit


LOGGER = logging.getLogger(__name__)


class TensorFlowDependencyError(ImportError):
    """Raised when TensorFlow is not installed in the active environment."""


@dataclass(frozen=True)
class DatasetBundle:
    """The three split-specific datasets consumed by future CNN training."""

    train: Any
    valid: Any
    test: Any


def _get_tensorflow() -> Any:
    """Import TensorFlow only when a dataset is actually requested."""

    try:
        return importlib.import_module("tensorflow")
    except ImportError as error:
        raise TensorFlowDependencyError(
            "TensorFlow is not installed. Use Python 3.10-3.13, create a fresh "
            "virtual environment, and install requirements.txt before EXP04."
        ) from error


def _decode_tensor_path(path_value: Any) -> Path:
    """Convert the scalar bytes value emitted by ``tf.numpy_function`` to a path."""

    if isinstance(path_value, np.ndarray):
        path_value = path_value.item()
    if isinstance(path_value, bytes):
        path_value = path_value.decode("utf-8")
    return Path(str(path_value))


def load_normalized_array(
    path_value: Any,
    image_shape: tuple[int, int, int],
    image_dtype: str,
) -> np.ndarray:
    """Load one validated EXP03 array and repeat critical checks at read time.

    The checks here protect a long running epoch if a file changes after the
    preflight validation but before TensorFlow reads it.
    """

    image_path = _decode_tensor_path(path_value)
    try:
        image = np.load(image_path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not load normalized array '{image_path}': {error}") from error
    if image.shape != image_shape:
        raise ValueError(
            f"{image_path.name} has shape {image.shape}; expected {image_shape}."
        )
    if str(image.dtype) != image_dtype:
        raise ValueError(
            f"{image_path.name} has dtype {image.dtype}; expected {image_dtype}."
        )
    if not np.isfinite(image).all():
        raise ValueError(f"{image_path.name} contains NaN or infinity.")
    return np.asarray(image, dtype=np.float32)


def _cache_dataset(
    dataset: Any,
    split: ValidatedSplit,
    config: EXP04Config,
    cache_directory: Path | None = None,
) -> Any:
    """Optionally cache loaded pre-augmentation tensors on disk.

    Caching occurs before shuffle and augmentation.  Therefore every epoch can
    receive fresh augmented views while avoiding repeated ``.npy`` reads.
    """

    if not config.pipeline.cache.enabled:
        return dataset

    cache_directory = cache_directory or config.pipeline.cache.directory
    cache_directory.mkdir(parents=True, exist_ok=True)
    cache_path = cache_directory / f"{split.name}-{split.fingerprint[:16]}.cache"
    LOGGER.info("Using disk cache for %s: %s", split.name, cache_path)
    return dataset.cache(str(cache_path))


def _encode_label(label: Any, config: EXP04Config, tensorflow: Any) -> Any:
    """Return sparse integer labels or one-hot labels for Keras CNN training."""

    label = tensorflow.cast(label, tensorflow.int32)
    if config.pipeline.label_mode == "sparse":
        return label
    return tensorflow.one_hot(label, depth=config.data.num_classes, dtype=tensorflow.float32)


def build_split_dataset(
    split: ValidatedSplit,
    config: EXP04Config,
    *,
    training: bool,
    cache_directory: Path | None = None,
    inference: bool = False,
) -> Any:
    """Build one performant, correctly isolated TensorFlow dataset split.

    Training alone is shuffled and augmented.  Set ``inference=True`` to reuse
    this loader for ordered, augmentation-free feature extraction.
    """

    tensorflow = _get_tensorflow()
    paths = np.asarray([str(path) for path in split.image_paths], dtype=np.str_)
    labels = np.asarray(split.labels, dtype=np.int32)
    dataset = tensorflow.data.Dataset.from_tensor_slices((paths, labels))

    options = tensorflow.data.Options()
    options.experimental_deterministic = config.pipeline.deterministic
    dataset = dataset.with_options(options)

    def load_record(path: Any, label: Any) -> tuple[Any, Any]:
        image = tensorflow.numpy_function(
            func=lambda value: load_normalized_array(
                value,
                config.data.image_shape,
                config.data.image_dtype,
            ),
            inp=[path],
            Tout=tensorflow.float32,
        )
        image.set_shape(config.data.image_shape)
        return image, tensorflow.cast(label, tensorflow.int32)

    dataset = dataset.map(
        load_record,
        num_parallel_calls=tensorflow.data.AUTOTUNE,
        deterministic=config.pipeline.deterministic,
    )
    dataset = _cache_dataset(dataset, split, config, cache_directory)

    if training and not inference:
        if config.pipeline.shuffle.enabled:
            buffer_size = min(config.pipeline.shuffle.buffer_size, split.record_count)
            dataset = dataset.shuffle(
                buffer_size=buffer_size,
                seed=config.seed,
                reshuffle_each_iteration=config.pipeline.shuffle.reshuffle_each_iteration,
            )
        if config.augmentation.enabled:
            augmenter = FundusAugmenter(config.augmentation, config.seed)
            dataset = dataset.enumerate()

            def augment_record(position: Any, record: tuple[Any, Any]) -> tuple[Any, Any]:
                image, label = record
                return (
                    augmenter.tensorflow_map(
                        image,
                        position,
                        config.data.image_shape,
                    ),
                    label,
                )

            dataset = dataset.map(
                augment_record,
                num_parallel_calls=tensorflow.data.AUTOTUNE,
                deterministic=config.pipeline.deterministic,
            )

    dataset = dataset.map(
        lambda image, label: (image, _encode_label(label, config, tensorflow)),
        num_parallel_calls=tensorflow.data.AUTOTUNE,
        deterministic=config.pipeline.deterministic,
    )
    dataset = dataset.batch(
        config.pipeline.batch_size,
        drop_remainder=config.pipeline.drop_remainder_train if training and not inference else False,
    )
    return dataset.prefetch(tensorflow.data.AUTOTUNE)


def build_exp04_datasets(
    config: EXP04Config,
    validation_report: DatasetValidationReport,
    *,
    cache_directory: Path | None = None,
    inference: bool = False,
) -> DatasetBundle:
    """Build datasets after validation, optionally for ordered inference."""

    return DatasetBundle(
        train=build_split_dataset(
            validation_report.splits["train"],
            config,
            training=True,
            cache_directory=cache_directory,
            inference=inference,
        ),
        valid=build_split_dataset(
            validation_report.splits["valid"],
            config,
            training=False,
            cache_directory=cache_directory,
            inference=inference,
        ),
        test=build_split_dataset(
            validation_report.splits["test"],
            config,
            training=False,
            cache_directory=cache_directory,
            inference=inference,
        ),
    )


def set_tensorflow_seed(seed: int) -> None:
    """Set TensorFlow, NumPy, and Python-compatible Keras random seeds together."""

    tensorflow = _get_tensorflow()
    tensorflow.keras.utils.set_random_seed(seed)


__all__ = [
    "DatasetBundle",
    "TensorFlowDependencyError",
    "build_exp04_datasets",
    "build_split_dataset",
    "load_normalized_array",
    "set_tensorflow_seed",
]
