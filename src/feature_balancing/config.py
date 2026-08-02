"""Configuration loading for EXP06."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class EXP06ConfigurationError(ValueError):
    """Raised for an invalid EXP06 configuration."""


@dataclass(frozen=True)
class EXP06Config:
    project_root: Path
    config_path: Path
    seed: int
    inputs: Mapping[str, Path]
    output_dir: Path
    tsne_max_samples: int


def _path(root: Path, value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise EXP06ConfigurationError(f"'{field}' must be a non-empty path.")
    path = (root / value).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise EXP06ConfigurationError(f"'{field}' must remain in the project root.") from error
    return path


def load_exp06_config(config_path: Path, project_root: Path) -> EXP06Config:
    """Load the minimal EXP06 configuration."""
    root = Path(project_root).resolve()
    config_path = Path(config_path).resolve()
    with config_path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    try:
        experiment = raw["experiment"]
        inputs = raw["inputs"]
        seed = experiment["seed"]
        if experiment["milestone"] != 6 or not isinstance(seed, int) or seed < 0:
            raise ValueError
        required = (
            "train_features", "validation_features", "test_features", "train_labels",
            "validation_labels", "test_labels",
        )
        resolved = {key: _path(root, inputs[key], f"inputs.{key}") for key in required}
        output_dir = _path(root, raw["output_dir"], "output_dir")
        max_samples = raw["tsne_max_samples"]
        if not isinstance(max_samples, int) or max_samples < 2:
            raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise EXP06ConfigurationError("EXP06 YAML is incomplete or invalid.") from error
    return EXP06Config(root, config_path, seed, resolved, output_dir, max_samples)


__all__ = ["EXP06Config", "EXP06ConfigurationError", "load_exp06_config"]
