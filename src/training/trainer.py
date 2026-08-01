"""Reusable two-phase Keras trainer for EXP04 CNN baselines."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any

from src.training.artifacts import ExperimentArtifacts
from src.training.callbacks import create_callbacks
from src.training.config import EXP04Config
from src.training.model_factory import (
    ModelBundle,
    build_classifier,
    compile_classifier,
    configure_fine_tuning,
)
from src.training.runtime import get_tensorflow
from src.training.tf_dataset import DatasetBundle


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    """Best checkpoint model plus full two-phase history and timing data."""

    model: Any
    warmup_history: dict[str, list[float]]
    fine_tuning_history: dict[str, list[float]]
    epoch_durations: tuple[float, ...]
    total_training_time_seconds: float
    optimizer_state_preserved: bool
    trainable_backbone_layers: int

    @property
    def total_epochs(self) -> int:
        """Return the actual number of completed epochs across both phases."""

        return len(self.epoch_durations)


def _normalise_history(history: Any) -> dict[str, list[float]]:
    """Convert Keras History values to JSON-safe ordinary floats."""

    return {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }


def _best_monitored_value(
    history: dict[str, list[float]],
    monitor: str,
    mode: str,
) -> float:
    """Find the best observed metric needed to protect the phase-one checkpoint."""

    if monitor not in history or not history[monitor]:
        raise ValueError(
            f"Checkpoint monitor '{monitor}' was not returned by model.fit(). "
            "Check model.metrics and callback configuration."
        )
    if mode == "min":
        return min(history[monitor])
    if mode == "max":
        return max(history[monitor])
    if "acc" in monitor or monitor.startswith("fmeasure"):
        return max(history[monitor])
    return min(history[monitor])


def _assign_learning_rate(optimizer: Any, learning_rate: float) -> None:
    """Change an optimizer learning rate while retaining its slot variables."""

    current_rate = optimizer.learning_rate
    if hasattr(current_rate, "assign"):
        current_rate.assign(learning_rate)
    else:
        optimizer.learning_rate = learning_rate


class TwoPhaseCNNTrainer:
    """Train a frozen warm-up phase then optionally fine-tune a CNN backbone."""

    def __init__(self, config: EXP04Config, artifacts: ExperimentArtifacts) -> None:
        self.config = config
        self.artifacts = artifacts

    def _fit_warmup(self, model: Any, datasets: DatasetBundle) -> tuple[Any, dict[str, list[float]], list[float]]:
        """Train only the classifier head and save the best full-model checkpoint."""

        LOGGER.info("Warm-up started: backbone frozen for up to %d epochs.", self.config.training.warmup.epochs)
        callback_bundle = create_callbacks(self.config, self.artifacts, append_csv=False)
        history = model.fit(
            datasets.train,
            validation_data=datasets.valid,
            epochs=self.config.training.warmup.epochs,
            callbacks=callback_bundle.callbacks,
            verbose=self.config.training.verbose,
        )
        normalised = _normalise_history(history)
        if not self.artifacts.checkpoint_path.is_file():
            raise FileNotFoundError(
                "Warm-up completed without producing the required best checkpoint: "
                f"{self.artifacts.checkpoint_path}"
            )
        LOGGER.info("Warm-up completed and best checkpoint saved to %s", self.artifacts.checkpoint_path)
        return history, normalised, callback_bundle.timer.callback.epoch_durations

    def _reload_and_prepare_fine_tuning(
        self,
        phase_one_best: float,
    ) -> tuple[Any, bool, int, Any]:
        """Reload phase-one best model and expose configured backbone layers.

        Keras optimizers create variables only for trainable weights.  When new
        backbone variables become trainable, a fresh Adam optimizer is required;
        when no new layer is exposed, the loaded optimizer state is retained.
        """

        tensorflow = get_tensorflow()
        model = tensorflow.keras.models.load_model(self.artifacts.checkpoint_path)
        _, trainable_layers = configure_fine_tuning(model, self.config)
        optimizer_preserved = self.config.training.fine_tuning.unfreeze_layers == 0
        if optimizer_preserved:
            _assign_learning_rate(
                model.optimizer,
                self.config.training.fine_tuning.learning_rate,
            )
            model.compile(
                optimizer=model.optimizer,
                loss=self.config.model.loss,
                metrics=list(self.config.model.metrics),
            )
            LOGGER.info("Fine-tuning retains warm-up optimizer state; no new layers were unfrozen.")
        else:
            compile_classifier(
                model,
                self.config,
                self.config.training.fine_tuning.learning_rate,
            )
            LOGGER.info(
                "Fine-tuning uses a fresh Adam optimizer because %d backbone layers were exposed.",
                trainable_layers,
            )
        callback_bundle = create_callbacks(
            self.config,
            self.artifacts,
            append_csv=True,
            checkpoint_threshold=phase_one_best,
        )
        return model, optimizer_preserved, trainable_layers, callback_bundle

    def fit(self, datasets: DatasetBundle) -> TrainingResult:
        """Execute warm-up, reload the best checkpoint, and optionally fine-tune."""

        started_at = time.perf_counter()
        bundle: ModelBundle = build_classifier(self.config)
        model = compile_classifier(
            bundle.classifier,
            self.config,
            self.config.training.warmup.learning_rate,
        )
        _, warmup_history, warmup_times = self._fit_warmup(model, datasets)

        fine_history: dict[str, list[float]] = {}
        fine_times: list[float] = []
        optimizer_preserved = False
        trainable_backbone_layers = 0
        if self.config.training.fine_tuning.enabled and self.config.training.fine_tuning.epochs:
            checkpoint = self.config.training.callbacks.checkpoint
            phase_one_best = _best_monitored_value(
                warmup_history,
                checkpoint.monitor,
                checkpoint.mode,
            )
            LOGGER.info("Fine-tuning started from the warm-up best checkpoint.")
            model, optimizer_preserved, trainable_backbone_layers, callbacks = (
                self._reload_and_prepare_fine_tuning(phase_one_best)
            )
            initial_epoch = len(warmup_times)
            fine_fit_history = model.fit(
                datasets.train,
                validation_data=datasets.valid,
                initial_epoch=initial_epoch,
                epochs=initial_epoch + self.config.training.fine_tuning.epochs,
                callbacks=callbacks.callbacks,
                verbose=self.config.training.verbose,
            )
            fine_history = _normalise_history(fine_fit_history)
            fine_times = callbacks.timer.callback.epoch_durations
            LOGGER.info("Fine-tuning completed.")

        tensorflow = get_tensorflow()
        best_model = tensorflow.keras.models.load_model(self.artifacts.checkpoint_path)
        total_time = time.perf_counter() - started_at
        LOGGER.info("Training completed in %.2f seconds.", total_time)
        return TrainingResult(
            model=best_model,
            warmup_history=warmup_history,
            fine_tuning_history=fine_history,
            epoch_durations=tuple(warmup_times + fine_times),
            total_training_time_seconds=total_time,
            optimizer_state_preserved=optimizer_preserved,
            trainable_backbone_layers=trainable_backbone_layers,
        )


__all__ = ["TrainingResult", "TwoPhaseCNNTrainer"]
