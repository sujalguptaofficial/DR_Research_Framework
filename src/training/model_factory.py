"""Reusable TensorFlow/Keras CNN construction and fine-tuning controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from src.models.densenet121 import build_densenet121_backbone
from src.models.resnet50 import build_resnet50_backbone
from src.training.config import EXP04Config
from src.training.runtime import get_tensorflow


class ModelConfigurationError(ValueError):
    """Raised when configured model settings cannot form a valid classifier."""


@dataclass(frozen=True)
class ModelBundle:
    """Classifier and backbone returned together for later feature extraction."""

    classifier: Any
    backbone: Any


def _backbone_builder(architecture: str, tensorflow: Any) -> Callable[..., Any]:
    """Return the Keras application constructor for a supported architecture."""

    builders: dict[str, Callable[..., Any]] = {
        "resnet50": build_resnet50_backbone,
        "densenet121": build_densenet121_backbone,
    }
    if architecture not in builders:
        raise ModelConfigurationError(
            f"{architecture!r} is not implemented in EXP04; use 'resnet50' or "
            "'densenet121'."
        )
    return builders[architecture]


def build_classifier(config: EXP04Config) -> ModelBundle:
    """Build an ImageNet-pretrained CNN plus configurable classification head.

    The backbone starts frozen for warm-up.  The caller later uses
    :func:`configure_fine_tuning` to expose the requested final layers.
    """

    tensorflow = get_tensorflow()
    builder = _backbone_builder(config.model.architecture, tensorflow)
    inputs = tensorflow.keras.Input(shape=config.data.image_shape, name="retinal_image")
    backbone = builder(config.data.image_shape, config.model.weights, tensorflow)
    backbone.trainable = False
    # During warm-up every backbone layer is non-trainable. During fine-tuning
    # Keras follows each layer's `trainable` flag, including the configurable
    # BatchNormalization policy.
    features = backbone(inputs)
    pooled = tensorflow.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(
        features
    )
    hidden = tensorflow.keras.layers.Dense(
        config.model.dense_units,
        activation=config.model.activation,
        name="classification_dense",
    )(pooled)
    dropped = tensorflow.keras.layers.Dropout(
        config.model.dropout_rate,
        name="classification_dropout",
    )(hidden)
    outputs = tensorflow.keras.layers.Dense(
        config.data.num_classes,
        activation=config.model.classifier_activation,
        name="classification_output",
    )(dropped)
    classifier = tensorflow.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name=f"{config.model.architecture}_classifier",
    )
    return ModelBundle(classifier=classifier, backbone=backbone)


def compile_classifier(model: Any, config: EXP04Config, learning_rate: float) -> Any:
    """Compile a model with the configured loss/metrics and a fresh Adam optimizer."""

    tensorflow = get_tensorflow()
    optimizer = tensorflow.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=config.model.loss, metrics=list(config.model.metrics))
    return model


def configure_fine_tuning(
    model: Any,
    config: EXP04Config,
) -> tuple[Any, int]:
    """Unfreeze the requested trailing backbone layers and optionally freeze BatchNorm.

    Returns the backbone and number of trainable backbone layers.  Batch
    normalization stays frozen by default because its moving statistics are
    often unstable on the small APTOS training set.
    """

    tensorflow = get_tensorflow()
    try:
        backbone = model.get_layer(config.model.architecture)
    except ValueError as error:
        raise ModelConfigurationError("The requested CNN backbone is missing from model.") from error

    requested = config.training.fine_tuning.unfreeze_layers
    if requested > len(backbone.layers):
        raise ModelConfigurationError(
            f"Requested {requested} unfrozen layers, but backbone has only "
            f"{len(backbone.layers)} layers."
        )
    backbone.trainable = True
    frozen_count = len(backbone.layers) - requested
    trainable_layers = 0
    for index, layer in enumerate(backbone.layers):
        should_train = index >= frozen_count
        if config.training.fine_tuning.freeze_batch_normalization and isinstance(
            layer, tensorflow.keras.layers.BatchNormalization
        ):
            should_train = False
        layer.trainable = should_train
        trainable_layers += int(should_train)
    return backbone, trainable_layers


def build_feature_extractor(model: Any, config: EXP04Config) -> Any:
    """Expose the trained Global Average Pooling vector for Milestone 5 reuse."""

    tensorflow = get_tensorflow()
    try:
        output = model.get_layer("global_average_pooling").output
    except ValueError as error:
        raise ModelConfigurationError("GlobalAveragePooling layer is missing from classifier.") from error
    return tensorflow.keras.Model(
        inputs=model.input,
        outputs=output,
        name=f"{config.model.architecture}_feature_extractor",
    )


def parameter_counts(model: Any) -> dict[str, int]:
    """Return total, trainable, and non-trainable parameter counts for reporting."""

    trainable = int(sum(variable.shape.num_elements() for variable in model.trainable_weights))
    non_trainable = int(
        sum(variable.shape.num_elements() for variable in model.non_trainable_weights)
    )
    return {
        "total_parameters": trainable + non_trainable,
        "trainable_parameters": trainable,
        "non_trainable_parameters": non_trainable,
    }


__all__ = [
    "ModelBundle", "ModelConfigurationError", "build_classifier", "build_feature_extractor",
    "compile_classifier", "configure_fine_tuning", "parameter_counts",
]
