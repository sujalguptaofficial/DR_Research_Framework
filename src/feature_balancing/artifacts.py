"""EXP06-only artifact paths."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.feature_balancing.config import EXP06Config


@dataclass(frozen=True)
class EXP06Artifacts:
    root: Path
    features: Path
    reports: Path
    visualizations: Path
    logs: Path

    @classmethod
    def from_config(cls, config: EXP06Config) -> "EXP06Artifacts":
        root = config.output_dir
        return cls(root, root / "features", root / "reports", root / "visualizations", root / "logs")

    def create(self) -> None:
        for path in (self.features, self.reports, self.visualizations, self.logs):
            path.mkdir(parents=True, exist_ok=True)


__all__ = ["EXP06Artifacts"]
