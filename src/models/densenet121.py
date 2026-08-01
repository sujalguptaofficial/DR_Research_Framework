"""DenseNet121 backbone construction for the EXP04 CNN baseline."""

from __future__ import annotations

from typing import Any


def build_densenet121_backbone(
    input_shape: tuple[int, int, int],
    weights: str | None,
    tensorflow: Any,
) -> Any:
    """Create a top-less DenseNet121 backbone with optional ImageNet weights.

    Its final convolutional feature map is pooled by the shared classifier
    factory, producing DenseNet121's 1,024-dimensional GAP feature vector.
    """

    return tensorflow.keras.applications.DenseNet121(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
    )


__all__ = ["build_densenet121_backbone"]
