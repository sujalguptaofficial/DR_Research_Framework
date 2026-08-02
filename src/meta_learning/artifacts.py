"""EXP07 artifact locations."""
from dataclasses import dataclass
from pathlib import Path
from src.meta_learning.config import EXP07Config


@dataclass(frozen=True)
class EXP07Artifacts:
    root: Path
    models: Path
    metrics: Path
    predictions: Path
    logs: Path
    tensorboard: Path
    reports: Path
    visualizations: Path

    @classmethod
    def from_config(cls, config: EXP07Config) -> "EXP07Artifacts":
        root = config.output_dir
        return cls(root, *(root / name for name in ("models", "metrics", "predictions", "logs", "tensorboard", "reports", "visualizations")))

    def create(self) -> None:
        for path in (self.models, self.metrics, self.predictions, self.logs, self.tensorboard, self.reports, self.visualizations):
            path.mkdir(parents=True, exist_ok=True)
