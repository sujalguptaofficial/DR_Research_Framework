"""EXP06 deterministic training-feature SMOTEENN entry point."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import shutil
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_balancing.artifacts import EXP06Artifacts
from src.feature_balancing.config import EXP06ConfigurationError, load_exp06_config
from src.feature_balancing.pipeline import (
    BalanceValidationError,
    balance_training_features,
    save_reports,
    validate_inputs,
)
from src.feature_balancing.visualization import generate_figures


def main() -> int:
    parser = argparse.ArgumentParser(description="Balance EXP05 training features with SMOTEENN.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "exp06_smoteenn.yaml")
    parser.add_argument("--validate-only", action="store_true")
    arguments = parser.parse_args()
    try:
        config = load_exp06_config(arguments.config, PROJECT_ROOT)
        artifacts = EXP06Artifacts.from_config(config)
        checks = validate_inputs(config)
        if arguments.validate_only:
            print("EXP06 inputs and output location validated successfully.")
            return 0
        artifacts.create()
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(artifacts.logs / "smoteenn.log", encoding="utf-8"),
            ],
            force=True,
        )
        shutil.copy2(config.config_path, artifacts.root / "config.yaml")
        features = np.load(config.inputs["train_features"], allow_pickle=False)
        labels = np.load(config.inputs["train_labels"], allow_pickle=False)
        result = balance_training_features(features, labels, config.seed)
        save_reports(result, config, artifacts, checks)
        generate_figures(
            result.before,
            result.after_enn,
            features,
            result.features,
            config.seed,
            config.tsne_max_samples,
            artifacts.visualizations,
        )
        logging.info("EXP06 completed: %d -> %d samples, k_neighbors=%d", len(labels), len(result.labels), result.k_neighbors)
        return 0
    except (EXP06ConfigurationError, BalanceValidationError, FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
