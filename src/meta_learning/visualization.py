"""Regenerate EXP07 evaluation plots from persisted history and probabilities."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

from src.visualization.style import set_publication_style

LOGGER = logging.getLogger(__name__)


def _validate_inputs(history: dict[str, list[float]], labels: np.ndarray, probabilities: np.ndarray) -> None:
    if not history or not any(history.values()):
        raise ValueError("EXP07 history is empty; cannot regenerate visualizations.")
    if probabilities.ndim != 2 or probabilities.shape[0] != len(labels):
        raise ValueError("Prediction probabilities and labels have incompatible shapes.")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("Prediction probabilities contain invalid values.")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Prediction probability rows must sum to one.")


def _learning_rates(history: dict[str, list[float]], fallback: float | None) -> list[float]:
    for key in ("learning_rate", "lr"):
        values = history.get(key, [])
        if values:
            rates = [float(value) for value in values]
            if all(np.isfinite(rates)) and all(value > 0 for value in rates):
                return rates
            raise ValueError(f"History learning-rate values under '{key}' are invalid.")
    if fallback is None or not np.isfinite(fallback) or fallback <= 0:
        raise ValueError("No valid learning-rate history or optimizer fallback was supplied.")
    LOGGER.info("No learning-rate history was saved; plotting constant configured rate %.8g.", fallback)
    length = max(len(history.get("loss", [])), len(history.get("val_loss", [])), 1)
    return [float(fallback)] * length


def _plot_learning_rate(history: dict[str, list[float]], output: Path, fallback: float | None) -> None:
    rates = _learning_rates(history, fallback)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(range(1, len(rates) + 1), rates, marker="o", label="learning rate")
    axis.set(xlabel="Epoch", ylabel="Learning rate", title="Learning-rate schedule")
    axis.legend(); figure.savefig(output / "learning_rate_schedule.png"); plt.close(figure)


def _plot_roc(labels: np.ndarray, probabilities: np.ndarray, output: Path) -> None:
    classes = probabilities.shape[1]
    encoded = label_binarize(labels, classes=np.arange(classes))
    figure, axis = plt.subplots(figsize=(8, 6)); plotted = 0
    for index in range(classes):
        if encoded[:, index].sum() == 0 or encoded[:, index].sum() == len(encoded):
            continue
        false_positive, true_positive, _ = roc_curve(encoded[:, index], probabilities[:, index])
        axis.plot(false_positive, true_positive, label=f"Class {index} (AUC={auc(false_positive, true_positive):.3f})")
        plotted += 1
    if not plotted:
        plt.close(figure); raise ValueError("ROC requires both positive and negative samples for at least one class.")
    macro_auc = float(np.mean([auc(*roc_curve(encoded[:, i], probabilities[:, i])[:2]) for i in range(classes) if 0 < encoded[:, i].sum() < len(encoded)]))
    axis.plot([0, 1], [0, 1], "k--", label="chance")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title=f"One-vs-Rest ROC (macro AUC={macro_auc:.3f})")
    axis.legend(); figure.savefig(output / "roc_curve.png"); plt.close(figure)


def _plot_precision_recall(labels: np.ndarray, probabilities: np.ndarray, output: Path) -> None:
    classes = probabilities.shape[1]
    encoded = label_binarize(labels, classes=np.arange(classes))
    figure, axis = plt.subplots(figsize=(8, 6)); plotted = 0; average_precisions = []
    for index in range(classes):
        if encoded[:, index].sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(encoded[:, index], probabilities[:, index])
        average_precision = float(average_precision_score(encoded[:, index], probabilities[:, index]))
        average_precisions.append(average_precision)
        axis.plot(recall, precision, label=f"Class {index} (AP={average_precision:.3f})"); plotted += 1
    if not plotted:
        plt.close(figure); raise ValueError("Precision–Recall requires at least one represented class.")
    axis.set(xlabel="Recall", ylabel="Precision", title=f"One-vs-Rest Precision–Recall (macro AP={np.mean(average_precisions):.3f})")
    axis.legend(); figure.savefig(output / "precision_recall_curve.png"); plt.close(figure)


def regenerate_incorrect_figures(
    history: dict[str, list[float]],
    labels: np.ndarray,
    probabilities: np.ndarray,
    output: Path,
    fallback_learning_rate: float | None = None,
) -> None:
    """Regenerate only the three flawed figures without training or inference."""
    labels = np.asarray(labels, dtype=np.int32)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    _validate_inputs(history, labels, probabilities)
    output.mkdir(parents=True, exist_ok=True); set_publication_style()
    _plot_learning_rate(history, output, fallback_learning_rate)
    _plot_roc(labels, probabilities, output)
    _plot_precision_recall(labels, probabilities, output)

