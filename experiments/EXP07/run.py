"""Train and evaluate the EXP07 Transformer meta-learner."""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meta_learning.artifacts import EXP07Artifacts
from src.meta_learning.config import load_exp07_config
from src.meta_learning.model import build_transformer
from src.meta_learning.pipeline import (
    NumericalStabilityCallback,
    evaluate,
    load_and_validate,
    save_outputs,
)
from src.meta_learning.visualization import regenerate_incorrect_figures
from src.training.runtime import configure_reproducibility, get_tensorflow

LOGGER = logging.getLogger(__name__)


def build_training_dataset(
    tf,
    features,
    labels,
    batch_size: int,
    shuffle: bool,
    seed: int,
):
    """Build the training tf.data pipeline with optional epoch-level shuffling.

    SMOTEENN outputs resampled records ordered monotonically by class label
    (Grades 0 through 4). Shuffling before batching is required to prevent
    consecutive late-epoch batches from containing only Grade 4 samples.
    """
    ds = tf.data.Dataset.from_tensor_slices((features, labels))
    if shuffle:
        ds = ds.shuffle(
            buffer_size=len(labels),
            seed=seed,
            reshuffle_each_iteration=True,
        )
    return ds.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train EXP07 Transformer meta-learner")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "exp07_transformer.yaml",
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Disable post-SMOTEENN dataset shuffling to reproduce the unshuffled collapse.",
    )
    args = parser.parse_args()

    config = load_exp07_config(args.config, ROOT)
    data = load_and_validate(config)
    artifacts = EXP07Artifacts.from_config(config)
    if args.validate_only:
        print("EXP07 inputs, configuration, and output location validated successfully.")
        return 0

    artifacts.create()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(artifacts.logs / "training.log", encoding="utf-8"),
        ],
        force=True,
    )
    shutil.copy2(config.config_path, artifacts.root / "config.yaml")

    tf = get_tensorflow()
    repro = type("Repro", (), {"enable_op_determinism": True, "mixed_precision": False})()
    configure_reproducibility(config.seed, repro)

    model = build_transformer(config)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.training["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model_summary: list[str] = []
    model.summary(print_fn=model_summary.append)
    (artifacts.reports / "model_summary.txt").write_text(
        "\n".join(model_summary),
        encoding="utf-8",
    )

    train_x, train_y = data["train"]
    valid_x, valid_y = data["validation"]
    use_shuffle = bool(config.training.get("shuffle", True)) and not args.no_shuffle
    LOGGER.info("Training dataset shuffle enabled: %s", use_shuffle)

    train_ds = build_training_dataset(
        tf,
        train_x,
        train_y,
        batch_size=config.training["batch_size"],
        shuffle=use_shuffle,
        seed=config.seed,
    )
    valid_ds = (
        tf.data.Dataset.from_tensor_slices((valid_x, valid_y))
        .batch(config.training["batch_size"], drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            artifacts.models / "best_transformer.keras",
            monitor=config.training["validation_metric"],
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            artifacts.models / "last_transformer.keras",
            save_best_only=False,
        ),
        tf.keras.callbacks.CSVLogger(artifacts.logs / "training_epochs.csv"),
        NumericalStabilityCallback(tf).callback(),
    ]
    if config.training["tensorboard"]:
        callbacks.append(tf.keras.callbacks.TensorBoard(log_dir=artifacts.tensorboard))
    if config.training["early_stopping"]["enabled"]:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=config.training["validation_metric"],
                mode="max",
                patience=config.training["early_stopping"]["patience"],
                min_delta=config.training["early_stopping"]["min_delta"],
                restore_best_weights=True,
            )
        )
    if config.training["reduce_lr_on_plateau"]["enabled"]:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=config.training["validation_metric"],
                mode="max",
                patience=config.training["reduce_lr_on_plateau"]["patience"],
                factor=config.training["reduce_lr_on_plateau"]["factor"],
                min_lr=config.training["reduce_lr_on_plateau"]["min_learning_rate"],
            )
        )

    started = time.perf_counter()
    fit = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=config.training["epochs"],
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.perf_counter() - started

    best = tf.keras.models.load_model(artifacts.models / "best_transformer.keras")
    validation = evaluate(
        best,
        valid_x,
        valid_y,
        config.training["batch_size"],
        config.model["num_classes"],
    )
    test = evaluate(
        best,
        data["test"][0],
        data["test"][1],
        config.training["batch_size"],
        config.model["num_classes"],
    )
    history = {key: [float(v) for v in values] for key, values in fit.history.items()}
    save_outputs(config, artifacts, data, best, history, validation, test, elapsed)
    regenerate_incorrect_figures(
        history,
        data["test"][1],
        test[1],
        artifacts.visualizations,
        fallback_learning_rate=config.training["learning_rate"],
    )
    best.save(artifacts.models / "transformer.keras")
    LOGGER.info("EXP07 completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
