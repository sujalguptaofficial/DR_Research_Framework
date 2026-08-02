"""Minimal validated configuration for EXP05 feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class EXP05ConfigurationError(ValueError):
    """Raised when the EXP05 YAML configuration is incomplete or unsafe."""


@dataclass(frozen=True)
class EXP05Config:
    """Paths and reproducibility settings for dual-CNN feature extraction."""

    project_root: Path
    config_path: Path
    experiment_name: str
    milestone: int
    seed: int
    exp04_config_path: Path
    resnet50_model_path: Path
    densenet121_model_path: Path
    output_dir: Path


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise EXP05ConfigurationError(f"'{name}' must be a YAML mapping.")
    return value


def _required(mapping: Mapping[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise EXP05ConfigurationError(f"Missing '{section}.{key}' in the YAML file.")
    return mapping[key]


def _path(project_root: Path, value: Any, field_name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise EXP05ConfigurationError(f"'{field_name}' must be a non-empty path string.")
    candidate = (project_root / value).resolve()
    try:
        candidate.relative_to(project_root)
    except ValueError as error:
        raise EXP05ConfigurationError(
            f"'{field_name}' must stay inside the project root: {value}"
        ) from error
    return candidate


def load_exp05_config(config_path: Path, project_root: Path) -> EXP05Config:
    """Load EXP05 settings without duplicating the EXP04 data configuration."""

    project_root = Path(project_root).resolve()
    config_path = Path(config_path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"EXP05 configuration was not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        raw = _mapping(yaml.safe_load(stream) or {}, "root")
    experiment = _mapping(_required(raw, "experiment", "root"), "experiment")
    models = _mapping(_required(raw, "models", "root"), "models")
    milestone = _required(experiment, "milestone", "experiment")
    seed = _required(experiment, "seed", "experiment")
    if not isinstance(milestone, int) or isinstance(milestone, bool) or milestone != 5:
        raise EXP05ConfigurationError("'experiment.milestone' must be the integer 5.")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise EXP05ConfigurationError("'experiment.seed' must be a non-negative integer.")
    return EXP05Config(
        project_root=project_root,
        config_path=config_path,
        experiment_name=str(_required(experiment, "name", "experiment")),
        milestone=milestone,
        seed=seed,
        exp04_config_path=_path(
            project_root,
            _required(raw, "exp04_config", "root"),
            "exp04_config",
        ),
        resnet50_model_path=_path(
            project_root,
            _required(models, "resnet50", "models"),
            "models.resnet50",
        ),
        densenet121_model_path=_path(
            project_root,
            _required(models, "densenet121", "models"),
            "models.densenet121",
        ),
        output_dir=_path(project_root, _required(raw, "output_dir", "root"), "output_dir"),
    )


__all__ = ["EXP05Config", "EXP05ConfigurationError", "load_exp05_config"]
