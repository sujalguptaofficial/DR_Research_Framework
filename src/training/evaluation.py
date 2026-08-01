"""Validation evaluation, prediction export, and publication-quality plots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.training.artifacts import ExperimentArtifacts
from src.training.config import EXP04Config
from src.training.project_structure import DatasetValidationReport
from src.training.reporting import write_json
from src.visualization.style import set_publication_style


@dataclass(frozen=True)
class EvaluationResult:
    """Predictions and scalar validation metrics generated from the best checkpoint."""

    true_labels: np.ndarray
    predicted_labels: np.ndarray
    probabilities: np.ndarray
    metrics: dict[str, float]


def _labels_from_dataset(dataset: Any) -> np.ndarray:
    """Extract labels in validation dataset order without reading metadata again."""

    labels: list[np.ndarray] = []
    for _, batch_labels in dataset:
        batch = batch_labels.numpy()
        labels.append(np.argmax(batch, axis=1) if batch.ndim > 1 else batch.astype(int))
    return np.concatenate(labels).astype(int)


def evaluate_validation_set(
    model: Any,
    validation_dataset: Any,
    config: EXP04Config,
) -> EvaluationResult:
    """Predict the untouched validation split and calculate requested classification metrics."""

    true_labels = _labels_from_dataset(validation_dataset)
    probabilities = np.asarray(model.predict(validation_dataset, verbose=0), dtype=np.float32)
    if probabilities.ndim != 2 or probabilities.shape[1] != config.data.num_classes:
        raise ValueError(
            f"Model prediction shape {probabilities.shape} does not match "
            f"{config.data.num_classes} classes."
        )
    predicted_labels = probabilities.argmax(axis=1).astype(int)
    if len(true_labels) != len(predicted_labels):
        raise ValueError("Validation labels and predictions have different lengths.")
    macro = precision_recall_fscore_support(
        true_labels, predicted_labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        true_labels, predicted_labels, average="weighted", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "balanced_accuracy": float(balanced_accuracy_score(true_labels, predicted_labels)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "cohen_kappa": float(cohen_kappa_score(true_labels, predicted_labels)),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(true_labels, predicted_labels, weights="quadratic")
        ),
    }
    return EvaluationResult(true_labels, predicted_labels, probabilities, metrics)


def save_evaluation_artifacts(
    result: EvaluationResult,
    validation_report: DatasetValidationReport,
    artifacts: ExperimentArtifacts,
    config: EXP04Config,
) -> None:
    """Save validation JSON, per-class CSV, prediction CSV, and confusion matrix."""

    write_json(result.metrics, artifacts.validation_metrics_path)
    target_names = [f"Grade {index}" for index in range(config.data.num_classes)]
    report = classification_report(
        result.true_labels,
        result.predicted_labels,
        labels=list(range(config.data.num_classes)),
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().rename_axis("class").reset_index().to_csv(
        artifacts.classification_report_path,
        index=False,
    )
    image_ids = [path.stem for path in validation_report.splits["valid"].image_paths]
    if len(image_ids) != len(result.true_labels):
        raise ValueError("Validated image IDs and validation predictions have different lengths.")
    prediction_probability = result.probabilities[
        np.arange(len(result.predicted_labels)), result.predicted_labels
    ]
    pd.DataFrame(
        {
            "image_id": image_ids,
            "true_label": result.true_labels,
            "predicted_label": result.predicted_labels,
            "prediction_probability": prediction_probability,
        }
    ).to_csv(artifacts.predictions_path, index=False)
    _plot_confusion_matrix(
        result,
        artifacts.confusion_matrix_path,
        target_names,
        config.model.architecture,
    )


def plot_training_curves(
    history: dict[str, list[float]],
    artifacts: ExperimentArtifacts,
    model_name: str,
) -> None:
    """Generate 300-dpi loss and accuracy curves from the complete history."""

    _plot_curve(history, "loss", "Loss", artifacts.loss_plot_path, model_name)
    _plot_curve(history, "accuracy", "Accuracy", artifacts.accuracy_plot_path, model_name)


def _plot_curve(
    history: dict[str, list[float]],
    metric: str,
    label: str,
    output_path: Path,
    model_name: str,
) -> None:
    """Render one training-versus-validation curve at publication resolution."""

    if metric not in history or f"val_{metric}" not in history:
        raise ValueError(f"History is missing '{metric}' or 'val_{metric}'.")
    set_publication_style()
    figure, axis = plt.subplots(figsize=(9, 6))
    epochs = np.arange(1, len(history[metric]) + 1)
    axis.plot(epochs, history[metric], label=f"Training {label.lower()}", linewidth=2.2)
    axis.plot(epochs, history[f"val_{metric}"], label=f"Validation {label.lower()}", linewidth=2.2)
    axis.set_title(f"{model_name} Baseline {label}")
    axis.set_xlabel("Epoch")
    axis.set_ylabel(label)
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _plot_confusion_matrix(
    result: EvaluationResult,
    output_path: Path,
    target_names: list[str],
    model_name: str,
) -> None:
    """Render a readable five-class validation confusion matrix at 300 dpi."""

    set_publication_style()
    matrix = confusion_matrix(
        result.true_labels,
        result.predicted_labels,
        labels=list(range(len(target_names))),
    )
    figure, axis = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        square=True,
        cbar=False,
        xticklabels=target_names,
        yticklabels=target_names,
        ax=axis,
    )
    axis.set_title(f"{model_name} Validation Confusion Matrix")
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


__all__ = [
    "EvaluationResult", "evaluate_validation_set", "plot_training_curves",
    "save_evaluation_artifacts",
]
