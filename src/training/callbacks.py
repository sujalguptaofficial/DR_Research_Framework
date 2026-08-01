"""Config-driven Keras callback construction for two-phase CNN training."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

from src.training.artifacts import ExperimentArtifacts
from src.training.config import EXP04Config
from src.training.runtime import get_tensorflow


class EpochTimer:
    """Keras callback recording wall-clock duration for every completed epoch."""

    def __init__(self) -> None:
        tensorflow = get_tensorflow()

        class _Timer(tensorflow.keras.callbacks.Callback):
            def __init__(self) -> None:
                super().__init__()
                self.epoch_durations: list[float] = []
                self._started_at = 0.0

            def on_epoch_begin(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
                self._started_at = time.perf_counter()

            def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
                self.epoch_durations.append(time.perf_counter() - self._started_at)

        self.callback = _Timer()


@dataclass(frozen=True)
class CallbackBundle:
    """Callbacks and timer returned for one fit phase."""

    callbacks: list[Any]
    timer: EpochTimer


def create_callbacks(
    config: EXP04Config,
    artifacts: ExperimentArtifacts,
    *,
    append_csv: bool,
    checkpoint_threshold: float | None = None,
) -> CallbackBundle:
    """Build ModelCheckpoint, CSVLogger, TensorBoard, and optional callbacks.

    The checkpoint threshold carries the best warm-up value into fine-tuning,
    so phase two cannot overwrite the best configured backbone checkpoint with an inferior
    model simply because its callback starts with an empty history.
    """

    tensorflow = get_tensorflow()
    callback_config = config.training.callbacks
    checkpoint = callback_config.checkpoint
    callbacks: list[Any] = [
        tensorflow.keras.callbacks.ModelCheckpoint(
            filepath=str(artifacts.checkpoint_path),
            monitor=checkpoint.monitor,
            mode=checkpoint.mode,
            verbose=checkpoint.verbose,
            save_best_only=checkpoint.save_best_only,
            save_weights_only=checkpoint.save_weights_only,
            save_freq=checkpoint.save_freq,
            initial_value_threshold=checkpoint_threshold,
        ),
        tensorflow.keras.callbacks.CSVLogger(
            filename=str(artifacts.training_log_path),
            separator=callback_config.csv_separator,
            append=append_csv,
        ),
    ]
    tensorboard = callback_config.tensorboard
    if tensorboard.enabled:
        callbacks.append(
            tensorflow.keras.callbacks.TensorBoard(
                log_dir=str(artifacts.tensorboard_dir),
                histogram_freq=tensorboard.histogram_freq,
                write_graph=tensorboard.write_graph,
                update_freq=tensorboard.update_freq,
                profile_batch=tensorboard.profile_batch,
            )
        )
    early = callback_config.early_stopping
    if early.enabled:
        callbacks.append(
            tensorflow.keras.callbacks.EarlyStopping(
                monitor=early.monitor,
                mode=early.mode,
                patience=early.patience,
                min_delta=early.min_delta,
                restore_best_weights=early.restore_best_weights,
                start_from_epoch=early.start_from_epoch,
                verbose=early.verbose,
            )
        )
    reduce_lr = callback_config.reduce_lr_on_plateau
    if reduce_lr.enabled:
        callbacks.append(
            tensorflow.keras.callbacks.ReduceLROnPlateau(
                monitor=reduce_lr.monitor,
                mode=reduce_lr.mode,
                factor=reduce_lr.factor,
                patience=reduce_lr.patience,
                min_delta=reduce_lr.min_delta,
                cooldown=reduce_lr.cooldown,
                min_lr=reduce_lr.min_learning_rate,
                verbose=reduce_lr.verbose,
            )
        )
    timer = EpochTimer()
    callbacks.append(timer.callback)
    return CallbackBundle(callbacks=callbacks, timer=timer)


__all__ = ["CallbackBundle", "EpochTimer", "create_callbacks"]
