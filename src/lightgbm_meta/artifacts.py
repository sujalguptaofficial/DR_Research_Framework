"""Centralized EXP08 artifact paths."""
from dataclasses import dataclass
from pathlib import Path
from src.lightgbm_meta.config import EXP08Config


@dataclass(frozen=True)
class EXP08Artifacts:
    root: Path
    model: Path
    metrics: Path
    visualizations: Path
    reports: Path
    logs: Path

    @classmethod
    def from_config(cls, config: EXP08Config) -> "EXP08Artifacts":
        root = config.output_dir
        return cls(root, root / "models" / "lightgbm.pkl", root / "metrics", root / "visualizations", root / "reports", root / "logs")

    def create(self) -> None:
        for path in (self.model.parent, self.metrics, self.visualizations, self.reports, self.logs):
            path.mkdir(parents=True, exist_ok=True)
