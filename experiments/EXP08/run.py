"""Train the EXP08 LightGBM meta-learner."""
from __future__ import annotations
import argparse, logging, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.lightgbm_meta.artifacts import EXP08Artifacts
from src.lightgbm_meta.config import load_exp08_config
from src.lightgbm_meta.pipeline import build_model, evaluate, load_inputs, save_outputs, train_model
from src.lightgbm_meta.visualization import generate_figures


def main() -> int:
    parser = argparse.ArgumentParser(description="Train EXP08 LightGBM meta-learner")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "exp08_lightgbm.yaml")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(); config = load_exp08_config(args.config, ROOT); train_x, train_y, valid_x, valid_y = load_inputs(config); artifacts = EXP08Artifacts.from_config(config)
    if args.validate_only: print("EXP08 inputs, configuration, and output location validated successfully."); return 0
    artifacts.create(); logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", handlers=[logging.StreamHandler(), logging.FileHandler(artifacts.logs / "training.log", encoding="utf-8")], force=True); shutil.copy2(config.config_path, artifacts.root / "config.yaml")
    model, history, _ = train_model(build_model(config), train_x, train_y); metrics, probabilities = evaluate(model, valid_x, valid_y, config.model["num_classes"]); save_outputs(config, artifacts, model, history, metrics, valid_y, probabilities); generate_figures(model, valid_y, probabilities, metrics, artifacts.visualizations); logging.info("EXP08 completed successfully"); return 0


if __name__ == "__main__": raise SystemExit(main())
