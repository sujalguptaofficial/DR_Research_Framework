"""EXP04 entry point for configured CNN baseline training and evaluation."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path
import shutil
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.artifacts import ExperimentArtifacts
from src.training.config import ConfigurationError, load_exp04_config
from src.training.model_factory import build_feature_extractor
from src.training.project_structure import (
    DatasetValidationError,
    validate_exp04_dataset,
    write_validation_report,
)
from src.training.reporting import (
    build_training_metrics,
    save_history,
    save_training_metrics,
    write_experiment_summary,
)
from src.training.runtime import configure_reproducibility
from src.training.tf_dataset import TensorFlowDependencyError, build_exp04_datasets
from src.training.trainer import TwoPhaseCNNTrainer


LOGGER = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Read the optional YAML location and a dependency-free validation switch."""

    parser = argparse.ArgumentParser(
        description="Train and evaluate the configured EXP04 CNN baseline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "exp04_training.yaml",
        help="Path to the complete EXP04 YAML configuration.",
    )
    parser.add_argument(
        "--architecture",
        choices=("resnet50", "densenet121"),
        default=None,
        help="Optional backbone override (resnet50 or densenet121).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the CSV/NPY contract and write its report without TensorFlow.",
    )
    return parser.parse_args()


def configure_logging(log_path: Path) -> None:
    """Write timestamped training events to terminal and the EXP04 log artifact."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
        force=True,
    )


def validate_dataset_bundle(datasets: Any, config: Any) -> None:
    """Confirm the existing Milestone 2 datasets satisfy the model input contract."""

    for split_name, dataset in (("training", datasets.train), ("validation", datasets.valid)):
        if dataset is None:
            raise ValueError(f"The {split_name} dataset was not created.")
        images, labels = next(iter(dataset.take(1)))
        if tuple(images.shape[1:]) != config.data.image_shape:
            raise ValueError(
                f"{split_name.capitalize()} image shape {tuple(images.shape[1:])} "
                f"does not match configured shape {config.data.image_shape}."
            )
        if config.pipeline.label_mode == "one_hot":
            if labels.shape.rank != 2 or labels.shape[-1] != config.data.num_classes:
                raise ValueError(
                    f"{split_name.capitalize()} labels must be one-hot vectors with "
                    f"{config.data.num_classes} classes."
                )
        elif labels.shape.rank != 1:
            raise ValueError(f"{split_name.capitalize()} sparse labels must be rank 1.")


def main() -> int:
    """Execute validation, two-phase training, best-checkpoint evaluation, and reports."""

    arguments = parse_arguments()
    try:
        config = load_exp04_config(arguments.config, PROJECT_ROOT)
        if arguments.architecture is not None:
            config = replace(
                config,
                model=replace(config.model, architecture=arguments.architecture),
            )
        artifacts = ExperimentArtifacts.from_config(config)
        artifacts.create_directories()
        configure_logging(artifacts.log_path)
        shutil.copy2(config.config_path, artifacts.config_copy_path)

        LOGGER.info(
            "EXP04 Milestone %d %s baseline started with seed=%d.",
            config.milestone,
            config.model.architecture,
            config.seed,
        )
        validation_report = validate_exp04_dataset(config)
        write_validation_report(validation_report, artifacts.dataset_validation_path)
        LOGGER.info("Dataset validation completed without split leakage.")
        if arguments.validate_only:
            print("Dataset validation completed successfully.")
            return 0

        configure_reproducibility(config.seed, config.training.reproducibility)
        datasets = build_exp04_datasets(
            config,
            validation_report,
            cache_directory=artifacts.cache_dir,
        )
        validate_dataset_bundle(datasets, config)
        LOGGER.info("Training and validation datasets match the configured CNN contract.")

        # Plotting libraries are imported only for an actual TensorFlow run so
        # `--validate-only` remains fast and usable in a minimal environment.
        from src.training.evaluation import (
            evaluate_validation_set,
            plot_training_curves,
            save_evaluation_artifacts,
        )

        trainer = TwoPhaseCNNTrainer(config, artifacts)
        training_result = trainer.fit(datasets)
        history = save_history(training_result, artifacts)
        training_metrics = build_training_metrics(training_result, config, history)
        save_training_metrics(training_metrics, artifacts)
        plot_training_curves(history, artifacts, config.model.architecture)

        evaluation_result = evaluate_validation_set(
            training_result.model,
            datasets.valid,
            config,
        )
        save_evaluation_artifacts(
            evaluation_result,
            validation_report,
            artifacts,
            config,
        )
        feature_extractor = build_feature_extractor(training_result.model, config)
        feature_extractor.save(artifacts.feature_extractor_path)
        write_experiment_summary(
            config,
            artifacts,
            training_metrics,
            evaluation_result.metrics,
        )
        LOGGER.info("Evaluation completed; feature extractor saved to %s", artifacts.feature_extractor_path)
        LOGGER.info(
            "EXP04 Milestone %d %s baseline finished successfully.",
            config.milestone,
            config.model.architecture,
        )
        return 0
    except (
        ConfigurationError,
        DatasetValidationError,
        FileNotFoundError,
        TensorFlowDependencyError,
        ValueError,
    ) as error:
        LOGGER.error("EXP04 stopped safely: %s", error)
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
