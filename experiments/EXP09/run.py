"""Run the unchanged EXP09 CV/final protocol with hardened reporting."""
from __future__ import annotations
import argparse, logging, shutil, sys, time
from pathlib import Path
import joblib, numpy as np
from imblearn.combine import SMOTEENN
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.ensemble.artifacts import EXP09Artifacts
from src.ensemble.config import load_config
from src.ensemble.pipeline import compute_metrics, load_data, run_cv, set_reproducibility, validate_probabilities, write_reports
from src.ensemble.visualization import figures
from src.lightgbm_meta.pipeline import build_model

def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=ROOT / "configs/exp09_ensemble.yaml"); parser.add_argument("--validate-only", action="store_true"); args = parser.parse_args()
    config = load_config(args.config, ROOT); artifacts = EXP09Artifacts.from_config(config); artifacts.create(); data = load_data(config); tx, ty, vx, vy, xx, xy = data
    if args.validate_only: print("EXP09 inputs, configuration, and output paths validated successfully."); return 0
    set_reproducibility(config.seed); logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", handlers=[logging.StreamHandler(), logging.FileHandler(artifacts.logs / "training.log", encoding="utf-8")], force=True); shutil.copy2(config.path, config.output / "config.yaml")
    started = time.perf_counter(); oof, fold_metrics, fold_indices = run_cv(config, tx, ty, artifacts); oof_metrics = compute_metrics(ty, oof, config.model["num_classes"]); np.save(artifacts.oof / "oof_probabilities.npy", oof); from src.training.reporting import write_json; write_json(oof_metrics, artifacts.oof / "oof_metrics.json"); np.savetxt(artifacts.oof / "oof_predictions.csv", np.c_[np.arange(len(ty)), ty, oof.argmax(1), oof.max(1)], delimiter=",", header="sample_id,true_label,predicted_label,confidence", comments=""); figures(ty, oof, None, artifacts.oof, "oof_")
    final_started = time.perf_counter(); final_x, final_y = SMOTEENN(random_state=config.seed).fit_resample(tx, ty); final_model = build_model(config); final_model.fit(final_x, final_y); final_p = validate_probabilities(final_model.predict_proba(xx), len(xx), config.model["num_classes"]); final_seconds = time.perf_counter() - final_started; final_dir = artifacts.models / "final_model"; final_dir.mkdir(parents=True, exist_ok=True); joblib.dump(final_model, final_dir / "lightgbm.pkl"); np.save(config.output / "final_probabilities.npy", final_p); final_metrics = compute_metrics(xy, final_p, config.model["num_classes"]); write_json(final_metrics, config.output / "final_metrics.json"); np.savetxt(config.output / "final_predictions.csv", np.c_[np.arange(len(xy)), xy, final_p.argmax(1), final_p.max(1)], delimiter=",", header="sample_id,true_label,predicted_label,confidence", comments=""); figures(xy, final_p, final_model, artifacts.figures); write_reports(config, artifacts, xy, final_p, final_metrics, fold_metrics, fold_indices, {"train": len(tx), "validation": len(vx), "test": len(xx), "oof": len(oof)}); write_json({"cross_validation_seconds": float(final_started-started), "final_retraining_seconds": float(final_seconds), "total_seconds": float(time.perf_counter()-started)}, config.output / "runtime_report.json"); return 0

if __name__ == "__main__": raise SystemExit(main())
