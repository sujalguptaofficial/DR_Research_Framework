"""Regenerate the three flawed EXP07 figures without retraining."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meta_learning.artifacts import EXP07Artifacts
from src.meta_learning.config import load_exp07_config
from src.meta_learning.visualization import regenerate_incorrect_figures
from src.training.runtime import get_tensorflow


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate EXP07 evaluation figures only")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "exp07_transformer.yaml")
    args = parser.parse_args()
    config = load_exp07_config(args.config, ROOT)
    artifacts = EXP07Artifacts.from_config(config)
    history = json.loads((artifacts.metrics / "history.json").read_text(encoding="utf-8"))
    features = np.load(config.inputs["test_features"], mmap_mode="r", allow_pickle=False)
    labels = np.load(config.inputs["test_labels"], mmap_mode="r", allow_pickle=False)
    model_path = artifacts.models / "best_transformer.keras"
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved EXP07 checkpoint not found: {model_path}")
    probabilities = get_tensorflow().keras.models.load_model(model_path).predict(
        np.asarray(features, dtype=np.float32), batch_size=config.training["batch_size"], verbose=0
    )
    regenerate_incorrect_figures(
        history, np.asarray(labels, dtype=np.int32), np.asarray(probabilities), artifacts.visualizations,
        fallback_learning_rate=config.training["learning_rate"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
