"""Reusable, leakage-safe data and training components for EXP04."""

from src.training.config import EXP04Config, load_exp04_config
from src.training.project_structure import (
    DatasetValidationError,
    ProjectStructure,
    validate_exp04_dataset,
)
from src.training.tf_dataset import DatasetBundle, build_exp04_datasets
from src.training.trainer import TwoPhaseCNNTrainer

__all__ = [
    "DatasetBundle",
    "DatasetValidationError",
    "EXP04Config",
    "ProjectStructure",
    "build_exp04_datasets",
    "load_exp04_config",
    "TwoPhaseCNNTrainer",
    "validate_exp04_dataset",
]
