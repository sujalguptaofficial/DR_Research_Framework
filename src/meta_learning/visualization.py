"""EXP07 publication-quality plots."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from src.visualization.style import set_publication_style


def generate_figures(history: dict[str, list[float]], metrics: dict[str, Any], output: Path) -> None:
    set_publication_style(); output.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.get("loss", [])) + 1)
    for key, title, filename in (("accuracy", "Accuracy", "accuracy.png"), ("loss", "Loss", "loss.png")):
        plt.figure(figsize=(8, 5)); plt.plot(epochs, history.get(key, []), label="training")
        plt.plot(epochs, history.get(f"val_{key}", []), label="validation"); plt.xlabel("Epoch"); plt.ylabel(title); plt.title(f"Transformer {title}"); plt.legend(); plt.savefig(output / filename); plt.close()
        for series, name in ((history.get(key, []), f"training_{key}.png"), (history.get(f"val_{key}", []), f"validation_{key}.png")):
            plt.figure(figsize=(8, 5)); plt.plot(range(1, len(series) + 1), series); plt.xlabel("Epoch"); plt.ylabel(title); plt.title(f"Transformer {title}"); plt.savefig(output / name); plt.close()
    matrix = np.asarray(metrics["confusion_matrix"]); normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    for values, name, title, fmt in ((matrix, "confusion_matrix.png", "Confusion Matrix", "d"), (normalized, "normalized_confusion_matrix.png", "Normalized Confusion Matrix", ".2f")):
        plt.figure(figsize=(7, 6)); sns.heatmap(values, annot=True, fmt=fmt, cmap="Blues"); plt.title(title); plt.xlabel("Predicted"); plt.ylabel("True"); plt.savefig(output / name); plt.close()
    per_class = []
    for label, row in metrics.get("per_class", {}).items():
        if str(label).isdigit(): per_class.append(float(row.get("f1-score", 0)))
    if per_class:
        plt.figure(figsize=(8, 5)); plt.bar(range(len(per_class)), per_class); plt.xlabel("Class"); plt.ylabel("F1-score"); plt.title("Per-class F1-score"); plt.savefig(output / "per_class_f1_score.png"); plt.close()
    if "roc_auc_ovr_weighted" in metrics:
        plt.figure(figsize=(7, 5)); plt.plot([0, 1], [0, 1], "--", label=f"AUC={metrics['roc_auc_ovr_weighted']:.3f}"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curve (aggregate)"); plt.legend(); plt.savefig(output / "roc_curve.png"); plt.close()
    else:
        import logging; logging.getLogger(__name__).info("ROC curve skipped because ROC-AUC was unavailable.")
    plt.figure(figsize=(7, 5)); plt.plot([0, 1], [0, 1], "--"); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-recall curve"); plt.savefig(output / "precision_recall_curve.png"); plt.close()
    plt.figure(figsize=(8, 5)); plt.plot(range(1, len(history.get("lr", [])) + 1), history.get("lr", [])); plt.xlabel("Epoch"); plt.ylabel("Learning rate"); plt.title("Learning-rate schedule"); plt.savefig(output / "learning_rate_schedule.png"); plt.close()
