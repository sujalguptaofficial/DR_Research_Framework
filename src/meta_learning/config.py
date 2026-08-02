"""Validated EXP07 configuration."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml


class EXP07ConfigurationError(ValueError):
    """Raised for invalid EXP07 configuration."""


@dataclass(frozen=True)
class EXP07Config:
    project_root: Path
    config_path: Path
    seed: int
    inputs: dict[str, Path]
    output_dir: Path
    model: dict[str, Any]
    training: dict[str, Any]

    def resolved_dict(self) -> dict[str, Any]:
        return {
            "experiment": {"name": "EXP07", "milestone": 7, "seed": self.seed},
            "inputs": {key: str(value) for key, value in self.inputs.items()},
            "output_dir": str(self.output_dir), "model": self.model, "training": self.training,
        }


def _inside(root: Path, value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise EXP07ConfigurationError(f"{field} must be a non-empty path")
    result = (root / value).resolve()
    try:
        result.relative_to(root)
    except ValueError as error:
        raise EXP07ConfigurationError(f"{field} must remain inside project root") from error
    return result


def load_exp07_config(config_path: Path, project_root: Path) -> EXP07Config:
    root = Path(project_root).resolve()
    path = Path(config_path).resolve()
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    try:
        experiment, inputs = raw["experiment"], raw["inputs"]
        if experiment["milestone"] != 7 or not isinstance(experiment["seed"], int):
            raise ValueError
        names = ("train_features", "train_labels", "validation_features", "validation_labels", "test_features", "test_labels")
        resolved = {name: _inside(root, inputs[name], f"inputs.{name}") for name in names}
        output = _inside(root, raw["output_dir"], "output_dir")
        model, training = dict(raw["model"]), dict(raw["training"])
        required = ("input_dim", "num_classes", "token_count", "embedding_dim", "encoder_blocks", "attention_heads", "feed_forward_dim", "dropout_rate")
        if any(key not in model for key in required) or training["batch_size"] < 1 or training["epochs"] < 1:
            raise ValueError
        if model["input_dim"] != 3072 or model["num_classes"] != 5 or model["input_dim"] % model["token_count"]:
            raise ValueError
        if model["embedding_dim"] % model["attention_heads"]:
            raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise EXP07ConfigurationError("EXP07 YAML is incomplete or invalid") from error
    return EXP07Config(root, path, experiment["seed"], resolved, output, model, training)
