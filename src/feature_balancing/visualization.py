"""Publication-quality EXP06 balancing figures."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from src.visualization.style import save_figure, set_publication_style


def _bar(before: Mapping[int, int], after: Mapping[int, int], path: Path, percentage: bool) -> None:
    set_publication_style()
    labels = sorted(set(before) | set(after))
    first = np.array([before.get(label, 0) for label in labels], dtype=float)
    second = np.array([after.get(label, 0) for label in labels], dtype=float)
    if percentage:
        first = 100 * first / first.sum()
        second = 100 * second / second.sum()
    positions = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.bar(positions - .2, first, .4, label="Before")
    axis.bar(positions + .2, second, .4, label="After ENN")
    axis.set_xticks(positions, [f"Grade {label}" for label in labels])
    axis.set_ylabel("Percentage" if percentage else "Samples")
    axis.legend(frameon=False)
    save_figure(figure, path)


def generate_figures(before: Mapping[int, int], after: Mapping[int, int], original: np.ndarray, balanced: np.ndarray, seed: int, max_samples: int, output_dir: Path) -> None:
    """Generate required EXP06 distribution and feature-space figures."""
    _bar(before, after, output_dir / "before_after_distribution.png", False)
    _bar(before, after, output_dir / "before_after_percentage_distribution.png", True)
    set_publication_style()
    matrix = np.array([[before.get(label, 0) for label in sorted(after)], [after[label] for label in sorted(after)]])
    figure, axis = plt.subplots(figsize=(9, 4))
    sns.heatmap(matrix, annot=True, fmt=".0f", cmap="Blues", xticklabels=sorted(after), yticklabels=["Before", "After ENN"], ax=axis)
    save_figure(figure, output_dir / "class_balance_heatmap.png")
    _tsne(original, balanced, seed, max_samples, output_dir / "feature_space_tsne.png")
    _density(original, balanced, output_dir / "nearest_neighbor_density.png")
    _flow(output_dir / "smoteenn_pipeline_flow.png")
    _umap(original, balanced, seed, max_samples, output_dir / "feature_space_umap.png")


def _sample(matrix: np.ndarray, maximum: int, seed: int) -> np.ndarray:
    if len(matrix) <= maximum:
        return matrix
    return matrix[np.random.default_rng(seed).choice(len(matrix), maximum, replace=False)]


def _tsne(original: np.ndarray, balanced: np.ndarray, seed: int, maximum: int, path: Path) -> None:
    set_publication_style()
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    for axis, matrix, title in zip(axes, (_sample(original, maximum, seed), _sample(balanced, maximum, seed)), ("Original", "Balanced")):
        embedding = TSNE(n_components=2, random_state=seed, init="pca", learning_rate="auto").fit_transform(matrix)
        axis.scatter(embedding[:, 0], embedding[:, 1], s=8, alpha=.65)
        axis.set_title(f"{title} Feature Space")
    save_figure(figure, path)


def _density(original: np.ndarray, balanced: np.ndarray, path: Path) -> None:
    set_publication_style()
    figure, axis = plt.subplots(figsize=(9, 6))
    for matrix, label in ((original, "Before"), (balanced, "After ENN")):
        sample = _sample(matrix, 3000, 42)
        distances = NearestNeighbors(n_neighbors=2).fit(sample).kneighbors(sample)[0][:, 1]
        axis.hist(distances, bins=40, density=True, alpha=.5, label=label)
    axis.set_xlabel("Nearest-neighbor distance")
    axis.set_ylabel("Density")
    axis.legend(frameon=False)
    save_figure(figure, path)


def _flow(path: Path) -> None:
    set_publication_style()
    figure, axis = plt.subplots(figsize=(12, 3))
    axis.axis("off")
    for index, label in enumerate(("Original Features", "SMOTE", "ENN", "Balanced Features")):
        axis.text(index * 3, 0, label, ha="center", va="center", bbox={"boxstyle": "round,pad=.8", "facecolor": "#dbeafe"})
        if index:
            axis.annotate("", xy=(index * 3 - .7, 0), xytext=(index * 3 - 1.6, 0), arrowprops={"arrowstyle": "->"})
    axis.set_xlim(-2, 11)
    save_figure(figure, path)


def _umap(original: np.ndarray, balanced: np.ndarray, seed: int, maximum: int, path: Path) -> None:
    try:
        import umap
    except ImportError:
        return
    set_publication_style()
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    for axis, matrix, title in zip(axes, (_sample(original, maximum, seed), _sample(balanced, maximum, seed)), ("Original", "Balanced")):
        embedded = umap.UMAP(random_state=seed).fit_transform(matrix)
        axis.scatter(embedded[:, 0], embedded[:, 1], s=8, alpha=.65)
        axis.set_title(f"{title} UMAP")
    save_figure(figure, path)
