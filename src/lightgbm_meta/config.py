"""Validated configuration for EXP08."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml


class EXP08ConfigurationError(ValueError):
    """Raised when EXP08 configuration is invalid."""


@dataclass(frozen=True)
class EXP08Config:
    project_root: Path
    config_path: Path
    seed: int
    inputs: dict[str, Path]
    output_dir: Path
    model: dict[str, Any]
    evaluation: dict[str, Any]

    def resolved_dict(self) -> dict[str, Any]:
        return {"experiment": {"name": "EXP08", "milestone": 8, "seed": self.seed}, "inputs": {key: str(value) for key, value in self.inputs.items()}, "output_dir": str(self.output_dir), "model": self.model, "evaluation": self.evaluation}


def _inside(root: Path, value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise EXP08ConfigurationError(f"{field} must be a non-empty path")
    result = (root / value).resolve()
    try:
        result.relative_to(root)
    except ValueError as error:
        raise EXP08ConfigurationError(f"{field} must remain inside project root") from error
    return result


def load_exp08_config(config_path: Path, project_root: Path) -> EXP08Config:
    root, path = Path(project_root).resolve(), Path(config_path).resolve()
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    try:
        experiment, inputs = raw["experiment"], raw["inputs"]
        if experiment["milestone"] != 8 or not isinstance(experiment["seed"], int):
            raise ValueError
        names = ("train_features", "train_labels", "validation_features", "validation_labels")
        resolved = {name: _inside(root, inputs[name], f"inputs.{name}") for name in names}
        model, evaluation = dict(raw["model"]), dict(raw["evaluation"])
        if model["objective"] != "multiclass" or model["num_classes"] < 2 or model["n_estimators"] < 1 or model["learning_rate"] <= 0:
            raise ValueError
        if evaluation["split"] != "validation":
            raise ValueError
        output = _inside(root, raw["output_dir"], "output_dir")
    except (KeyError, TypeError, ValueError) as error:
        raise EXP08ConfigurationError("EXP08 YAML is incomplete or invalid") from error
    return EXP08Config(root, path, experiment["seed"], resolved, output, model, evaluation)
