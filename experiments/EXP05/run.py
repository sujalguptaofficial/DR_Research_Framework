"""EXP05 entry point: deterministic extraction from saved CNN feature models."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import logging
from pathlib import Path
import shutil
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extraction.artifacts import EXP05Artifacts
from src.feature_extraction.config import (
    EXP05Config,
    EXP05ConfigurationError,
    load_exp05_config,
)
from src.feature_extraction.pipeline import (
    FeatureValidationError,
    extract_all_features,
    write_checksums,
)
from src.training.config import EXP04Config, ConfigurationError, load_exp04_config
from src.training.project_structure import (
    DatasetValidationError,
    DatasetValidationReport,
    validate_exp04_dataset,
)
from src.training.runtime import configure_reproducibility, get_tensorflow
from src.training.tf_dataset import TensorFlowDependencyError, build_exp04_datasets


LOGGER = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Read the optional EXP05 configuration and no-write validation switch."""

    parser = argparse.ArgumentParser(description="Extract dual-CNN features for EXP05.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "exp05_feature_extraction.yaml",
        help="Path to the EXP05 feature-extraction configuration.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Validate configuration, inputs, and model files without loading "
            "models or writing outputs."
        ),
    )
    return parser.parse_args()


def _configure_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
        force=True,
    )


def _validate_preflight(
    exp05_config: EXP05Config,
    exp04_config: EXP04Config,
    artifacts: EXP05Artifacts,
) -> DatasetValidationReport:
    """Validate only inputs and paths; this deliberately loads no Keras weights."""

    for path in (exp05_config.resnet50_model_path, exp05_config.densenet121_model_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required feature extractor was not found: {path}")
    if not artifacts.root.parent.is_dir():
        raise FileNotFoundError(
            f"EXP05 output parent directory is unavailable: {artifacts.root.parent}"
        )
    return validate_exp04_dataset(exp04_config)


def main() -> int:
    """Extract 2,048 + 1,024 dimensional CNN vectors and write EXP05 only."""

    arguments = parse_arguments()
    try:
        exp05_config = load_exp05_config(arguments.config, PROJECT_ROOT)
        exp04_config = load_exp04_config(exp05_config.exp04_config_path, PROJECT_ROOT)
        artifacts = EXP05Artifacts.from_config(exp05_config)
        validation_report = _validate_preflight(exp05_config, exp04_config, artifacts)
        if arguments.validate_only:
            print(
                "EXP05 configuration, dataset, models, and output location "
                "validated successfully."
            )
            return 0

        artifacts.create_directories()
        _configure_logging(artifacts.log_path)
        shutil.copy2(exp05_config.config_path, artifacts.config_copy_path)
        started_at = datetime.now(timezone.utc)
        started_clock = time.perf_counter()
        LOGGER.info("EXP05 started at %s.", started_at.isoformat())
        LOGGER.info("Loading saved ResNet50 extractor: %s", exp05_config.resnet50_model_path)
        LOGGER.info("Loading saved DenseNet121 extractor: %s", exp05_config.densenet121_model_path)

        configure_reproducibility(exp05_config.seed, exp04_config.training.reproducibility)
        tensorflow = get_tensorflow()
        models = {
            "resnet50": tensorflow.keras.models.load_model(exp05_config.resnet50_model_path),
            "densenet121": tensorflow.keras.models.load_model(exp05_config.densenet121_model_path),
        }
        dataset_bundle = build_exp04_datasets(
            exp04_config,
            validation_report,
            cache_directory=artifacts.cache_dir,
            inference=True,
        )
        summary = extract_all_features(
            models,
            {
                "train": dataset_bundle.train,
                "validation": dataset_bundle.valid,
                "test": dataset_bundle.test,
            },
            validation_report,
            exp05_config,
            artifacts,
            tensorflow,
            started_at,
        )
        elapsed = time.perf_counter() - started_clock
        image_count = sum(summary.sample_counts.values())
        LOGGER.info("Dataset sizes: %s", dict(summary.sample_counts))
        LOGGER.info("Output root: %s", artifacts.root)
        LOGGER.info("EXP05 finished at %s.", datetime.now(timezone.utc).isoformat())
        LOGGER.info(
            "Extraction duration: %.2f seconds; throughput: %.2f images/second.",
            elapsed,
            image_count / elapsed,
        )
        write_checksums(artifacts)
        return 0
    except (
        ConfigurationError,
        DatasetValidationError,
        EXP05ConfigurationError,
        FeatureValidationError,
        FileNotFoundError,
        TensorFlowDependencyError,
        ValueError,
    ) as error:
        LOGGER.error("EXP05 stopped safely: %s", error)
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
