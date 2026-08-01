"""Training-only, deterministic Albumentations for normalized fundus arrays."""

from __future__ import annotations

import importlib
from typing import Any, Callable

import numpy as np

from src.preprocessing.normalize import IMAGENET_MEAN, IMAGENET_STD
from src.training.config import AugmentationConfig


class AugmentationDependencyError(ImportError):
    """Raised when Albumentations is unavailable in the active environment."""


def _get_albumentations() -> Any:
    """Import Albumentations lazily so non-TensorFlow validation stays usable."""

    try:
        return importlib.import_module("albumentations")
    except ImportError as error:
        raise AugmentationDependencyError(
            "Albumentations is required for training augmentation. Install the "
            "project requirements in a supported Python environment."
        ) from error


class FundusAugmenter:
    """Apply conservative, reproducible training augmentation to EXP03 arrays.

    EXP03 stores ImageNet-normalized RGB float32 arrays.  Albumentations works
    most naturally on image-space values, so this class temporarily reverses
    the normalization into ``[0, 1]``, augments the image, then applies the
    exact same ImageNet normalization again.  This preserves the contract
    expected by the future ImageNet-pretrained CNNs.
    """

    def __init__(self, config: AugmentationConfig, base_seed: int) -> None:
        self.config = config
        self.base_seed = int(base_seed)

    def _build_transform(self, seed: int) -> Any:
        """Create one independently seeded Albumentations transform pipeline."""

        augmentation = _get_albumentations()
        return augmentation.Compose(
            [
                augmentation.HorizontalFlip(
                    p=self.config.horizontal_flip_probability
                ),
                augmentation.Rotate(
                    limit=self.config.rotation_limit_degrees,
                    p=self.config.rotation_probability,
                ),
                augmentation.RandomBrightnessContrast(
                    brightness_limit=self.config.brightness_limit,
                    contrast_limit=self.config.contrast_limit,
                    p=self.config.brightness_contrast_probability,
                ),
            ],
            seed=seed,
        )

    @staticmethod
    def _to_image_space(image: np.ndarray) -> np.ndarray:
        """Reverse EXP03 ImageNet normalization and clip small numeric overshoots."""

        image = np.asarray(image, dtype=np.float32)
        return np.clip(image * IMAGENET_STD + IMAGENET_MEAN, 0.0, 1.0)

    @staticmethod
    def _to_imagenet_normalized(image: np.ndarray) -> np.ndarray:
        """Apply the EXP03 normalization contract after augmentation."""

        image = np.asarray(image, dtype=np.float32)
        return ((image - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)

    def augment(self, image: np.ndarray, position: int | np.integer) -> np.ndarray:
        """Augment one normalized image using a deterministic per-record seed.

        Parameters
        ----------
        image:
            A normalized EXP03 float32 RGB array with shape ``(224, 224, 3)``.
        position:
            Dataset position assigned after the seeded training shuffle.  It
            creates a local seed so parallel map workers cannot race over a
            shared random-number generator.

        Returns
        -------
        numpy.ndarray
            Augmented float32 image in ImageNet-normalized RGB space.
        """

        local_seed = (self.base_seed + int(position)) % (2**32 - 1)
        transform = self._build_transform(local_seed)
        augmented = transform(image=self._to_image_space(image))["image"]
        return self._to_imagenet_normalized(augmented)

    def tensorflow_map(self, image: Any, position: Any, image_shape: tuple[int, int, int]) -> Any:
        """Return a TensorFlow-compatible map result while keeping import time light.

        ``tf.numpy_function`` bridges the NumPy-based Albumentations library
        into a ``tf.data`` graph.  The static shape is restored immediately,
        allowing Keras to build CNN input layers without an unknown dimension.
        """

        try:
            tensorflow = importlib.import_module("tensorflow")
        except ImportError as error:
            raise ImportError("TensorFlow is required to build the tf.data pipeline.") from error

        augmented = tensorflow.numpy_function(
            func=self.augment,
            inp=[image, position],
            Tout=tensorflow.float32,
        )
        augmented.set_shape(image_shape)
        return augmented


__all__ = [
    "AugmentationDependencyError",
    "FundusAugmenter",
]
