"""History, metric, and text-report persistence for EXP04 training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.training.artifacts import ExperimentArtifacts
from src.training.config import EXP04Config
from src.training.model_factory import parameter_counts
from src.training.runtime import get_runtime_metadata, get_tensorflow
from src.training.trainer import TrainingResult


def write_json(payload: dict[str, Any], output_path: Path) -> None:
    """Write JSON with stable indentation so artifacts can be reviewed in Git."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def combined_history(result: TrainingResult) -> dict[str, list[float]]:
    """Join warm-up and fine-tuning metric lists in chronological epoch order."""

    keys = set(result.warmup_history).union(result.fine_tuning_history)
    return {
        key: result.warmup_history.get(key, []) + result.fine_tuning_history.get(key, [])
        for key in sorted(keys)
    }


def save_history(result: TrainingResult, artifacts: ExperimentArtifacts) -> dict[str, list[float]]:
    """Save every metric emitted by ``model.fit`` for both training phases."""

    joined = combined_history(result)
    write_json(
        {
            "warmup": result.warmup_history,
            "fine_tuning": result.fine_tuning_history,
            "combined": joined,
            "epoch_durations_seconds": list(result.epoch_durations),
        },
        artifacts.history_path,
    )
    return joined


def _final_learning_rate(model: Any) -> float:
    """Read the optimizer's final scalar learning rate after callbacks run."""

    tensorflow = get_tensorflow()
    return float(tensorflow.keras.backend.get_value(model.optimizer.learning_rate))


def build_training_metrics(
    result: TrainingResult,
    config: EXP04Config,
    history: dict[str, list[float]],
) -> dict[str, Any]:
    """Construct required training metrics and system provenance information."""

    validation_accuracy = history.get("val_accuracy", [])
    validation_loss = history.get("val_loss", [])
    if not validation_accuracy or not validation_loss:
        raise ValueError(
            "Training history lacks validation accuracy or validation loss. "
            "EXP04 requires the configured 'accuracy' metric."
        )
    best_index = int(np.argmax(validation_accuracy))
    counts = parameter_counts(result.model)
    metrics: dict[str, Any] = {
        "best_epoch": best_index + 1,
        "total_epochs": result.total_epochs,
        "best_validation_accuracy": float(validation_accuracy[best_index]),
        "best_validation_loss": float(min(validation_loss)),
        "training_accuracy": float(history["accuracy"][-1]),
        "validation_accuracy": float(validation_accuracy[-1]),
        "training_loss": float(history["loss"][-1]),
        "validation_loss": float(validation_loss[-1]),
        "total_training_time_seconds": float(result.total_training_time_seconds),
        "average_epoch_time": float(
            np.mean(result.epoch_durations) if result.epoch_durations else 0.0
        ),
        "final_learning_rate": _final_learning_rate(result.model),
        "optimizer_state_preserved_for_fine_tuning": result.optimizer_state_preserved,
        "trainable_backbone_layers_in_fine_tuning": result.trainable_backbone_layers,
        "configuration": {
            "architecture": config.model.architecture,
            "loss": config.model.loss,
            "metrics": list(config.model.metrics),
            "seed": config.seed,
            "input_shape": list(config.data.image_shape),
            "num_classes": config.data.num_classes,
        },
        **counts,
        **get_runtime_metadata(),
    }
    return metrics


def save_training_metrics(metrics: dict[str, Any], artifacts: ExperimentArtifacts) -> None:
    """Persist the compact training-metrics artifact required by EXP04."""

    write_json(metrics, artifacts.run_metrics_path)


def write_experiment_summary(
    config: EXP04Config,
    artifacts: ExperimentArtifacts,
    training_metrics: dict[str, Any],
    validation_metrics: dict[str, Any],
) -> None:
    """Write a human-readable final baseline summary alongside machine-readable JSON."""

    lines = [
        "=" * 70,
        f"EXP04 MILESTONE {config.milestone} — "
        f"{config.model.architecture.upper()} BASELINE SUMMARY",
        "=" * 70,
        f"Model name: {config.model.architecture}",
        f"Training time (seconds): {training_metrics['total_training_time_seconds']:.2f}",
        f"Best epoch: {training_metrics['best_epoch']}",
        f"Validation accuracy: {validation_metrics['accuracy']:.6f}",
        f"Weighted F1: {validation_metrics['weighted_f1']:.6f}",
        f"Balanced accuracy: {validation_metrics['balanced_accuracy']:.6f}",
        f"Quadratic weighted kappa: {validation_metrics['quadratic_weighted_kappa']:.6f}",
        f"Checkpoint path: {artifacts.checkpoint_path}",
        f"Feature extractor path: {artifacts.feature_extractor_path}",
        f"Total parameters: {training_metrics['total_parameters']}",
        f"Trainable parameters: {training_metrics['trainable_parameters']}",
        "=" * 70,
    ]
    with artifacts.summary_path.open("w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


__all__ = [
    "build_training_metrics", "combined_history", "save_history", "save_training_metrics",
    "write_experiment_summary", "write_json",
]
