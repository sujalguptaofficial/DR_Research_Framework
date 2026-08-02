"""Real LightGBM evaluation and feature-importance figures."""
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize
from src.visualization.style import set_publication_style


def generate_figures(model: object, labels: np.ndarray, probabilities: np.ndarray, metrics: dict, output: Path) -> None:
    set_publication_style(); output.mkdir(parents=True, exist_ok=True)
    classes = probabilities.shape[1]; encoded = label_binarize(labels, classes=np.arange(classes))
    matrix = np.asarray(metrics["confusion_matrix"]); normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    for values, name, title, fmt in ((matrix, "confusion_matrix.png", "Confusion Matrix", "d"), (normalized, "normalized_confusion_matrix.png", "Normalized Confusion Matrix", ".2f")):
        figure, axis = plt.subplots(figsize=(7, 6)); import seaborn as sns; sns.heatmap(values, annot=True, fmt=fmt, cmap="Blues", ax=axis); axis.set_title(title); axis.set_xlabel("Predicted"); axis.set_ylabel("True"); figure.savefig(output / name); plt.close(figure)
    figure, axis = plt.subplots(figsize=(8, 6)); aucs = []
    for index in range(classes):
        if 0 < encoded[:, index].sum() < len(encoded):
            fpr, tpr, _ = roc_curve(encoded[:, index], probabilities[:, index]); score = auc(fpr, tpr); aucs.append(score); axis.plot(fpr, tpr, label=f"Class {index} (AUC={score:.3f})")
    if not aucs: plt.close(figure); raise ValueError("Cannot compute a multiclass ROC curve on the evaluation split")
    axis.plot([0, 1], [0, 1], "k--", label="chance"); axis.set_title(f"One-vs-Rest ROC (macro AUC={np.mean(aucs):.3f})"); axis.set_xlabel("False positive rate"); axis.set_ylabel("True positive rate"); axis.legend(); figure.savefig(output / "roc_curve.png"); plt.close(figure)
    figure, axis = plt.subplots(figsize=(8, 6)); aps = []
    for index in range(classes):
        if encoded[:, index].sum() > 0:
            precision, recall, _ = precision_recall_curve(encoded[:, index], probabilities[:, index]); score = average_precision_score(encoded[:, index], probabilities[:, index]); aps.append(score); axis.plot(recall, precision, label=f"Class {index} (AP={score:.3f})")
    if not aps: plt.close(figure); raise ValueError("Cannot compute a multiclass Precision-Recall curve")
    axis.set_title(f"One-vs-Rest Precision-Recall (macro AP={np.mean(aps):.3f})"); axis.set_xlabel("Recall"); axis.set_ylabel("Precision"); axis.legend(); figure.savefig(output / "precision_recall_curve.png"); plt.close(figure)
    importance = np.asarray(model.feature_importances_, dtype=float)
    if importance.ndim != 1 or not np.isfinite(importance).all() or not importance.any(): raise ValueError("LightGBM feature importance is invalid")
    order = np.argsort(importance)[-30:]; figure, axis = plt.subplots(figsize=(10, 7)); axis.barh(np.arange(len(order)), importance[order]); axis.set_yticks(np.arange(len(order)), [f"feature_{i}" for i in order]); axis.set_xlabel("LightGBM split importance"); axis.set_title("Top LightGBM Feature Importance"); figure.tight_layout(); figure.savefig(output / "feature_importance.png"); plt.close(figure)
