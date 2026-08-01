"""ResNet50 backbone construction for the EXP04 CNN baseline."""

from __future__ import annotations

from typing import Any


def build_resnet50_backbone(
    input_shape: tuple[int, int, int],
    weights: str | None,
    tensorflow: Any,
) -> Any:
    """Create a top-less ResNet50 backbone with optional ImageNet weights.

    Parameters
    ----------
    input_shape:
        Height, width, and RGB channel count from the shared EXP04 data config.
    weights:
        Keras weight source, normally ``"imagenet"`` or ``None`` for an
        explicit random-initialisation ablation.
    tensorflow:
        Already-imported TensorFlow module, supplied by the trainer so this
        lightweight module does not import TensorFlow at package import time.
    """

    return tensorflow.keras.applications.ResNet50(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
    )


__all__ = ["build_resnet50_backbone"]
