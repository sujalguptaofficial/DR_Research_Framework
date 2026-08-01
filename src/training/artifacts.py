"""Centralized EXP04 output locations for configured CNN backbones."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.training.config import EXP04Config


@dataclass(frozen=True)
class ExperimentArtifacts:
    """All generated artifacts rooted at one configured EXP04 backbone directory."""

    root: Path
    checkpoint_path: Path
    feature_extractor_path: Path
    history_path: Path
    run_metrics_path: Path
    validation_metrics_path: Path
    training_log_path: Path
    classification_report_path: Path
    predictions_path: Path
    loss_plot_path: Path
    accuracy_plot_path: Path
    confusion_matrix_path: Path
    tensorboard_dir: Path
    cache_dir: Path
    dataset_validation_path: Path
    summary_path: Path
    config_copy_path: Path
    log_path: Path

    @classmethod
    def from_config(cls, config: EXP04Config) -> "ExperimentArtifacts":
        """Create the isolated publication artifact layout for one CNN backbone."""

        architecture = config.model.architecture
        root = config.data.paths.output_dir / architecture
        checkpoints = root / "checkpoints"
        models = root / "models"
        metrics = root / "metrics"
        predictions = root / "predictions"
        visualizations = root / "visualizations"
        reports = root / "reports"
        return cls(
            root=root,
            checkpoint_path=checkpoints / f"best_{architecture}.keras",
            feature_extractor_path=models / "feature_extractor.keras",
            history_path=metrics / "history.json",
            run_metrics_path=metrics / "metrics.json",
            validation_metrics_path=metrics / "validation_metrics.json",
            training_log_path=metrics / "training_log.csv",
            classification_report_path=metrics / "classification_report.csv",
            predictions_path=predictions / "validation_predictions.csv",
            loss_plot_path=visualizations / "loss.png",
            accuracy_plot_path=visualizations / "accuracy.png",
            confusion_matrix_path=visualizations / "confusion_matrix.png",
            tensorboard_dir=root / "tensorboard",
            cache_dir=root / "cache",
            dataset_validation_path=reports / "dataset_validation.json",
            summary_path=reports / "experiment_summary.txt",
            config_copy_path=root / "config.yaml",
            log_path=root / "logs" / "training.log",
        )

    def create_directories(self) -> None:
        """Create all parent folders before callbacks or reports write artifacts."""

        for path in (
            self.checkpoint_path,
            self.feature_extractor_path,
            self.history_path,
            self.run_metrics_path,
            self.validation_metrics_path,
            self.training_log_path,
            self.classification_report_path,
            self.predictions_path,
            self.loss_plot_path,
            self.accuracy_plot_path,
            self.confusion_matrix_path,
            self.tensorboard_dir / ".keep",
            self.cache_dir / ".keep",
            self.dataset_validation_path,
            self.summary_path,
            self.config_copy_path,
            self.log_path,
        ):
            path.parent.mkdir(parents=True, exist_ok=True)


__all__ = ["ExperimentArtifacts"]
