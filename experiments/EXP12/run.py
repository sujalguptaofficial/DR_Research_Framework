"""Run EXP12 leakage-aware controlled factorial ablation and paired bootstrap validation."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.utils.class_weight import compute_class_weight

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if (ROOT / ".keras_config").is_dir():
    os.environ["KERAS_HOME"] = str(ROOT / ".keras_config")

from src.exp12.ablation_stats import (
    analyze_hypersphere_geometry,
    bootstrap_confidence_intervals,
    compute_fold_smoteenn_counts,
    evaluate_multiclass_probabilities,
    paired_bootstrap_difference,
    run_smoteenn_with_stage_counts,
)


def fit_lightgbm(
    features: np.ndarray,
    labels: np.ndarray,
    lgb_cfg: dict,
    seed: int,
    cost_sensitive: bool,
) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective=lgb_cfg["objective"],
        num_class=int(lgb_cfg["num_classes"]),
        n_estimators=int(lgb_cfg["n_estimators"]),
        learning_rate=float(lgb_cfg["learning_rate"]),
        num_leaves=int(lgb_cfg["num_leaves"]),
        max_depth=int(lgb_cfg["max_depth"]),
        min_child_samples=int(lgb_cfg["min_child_samples"]),
        random_state=seed,
        deterministic=bool(lgb_cfg.get("deterministic", True)),
        force_col_wise=bool(lgb_cfg.get("force_col_wise", True)),
        verbose=-1,
    )
    if cost_sensitive:
        cw = compute_class_weight(
            "balanced",
            classes=np.arange(int(lgb_cfg["num_classes"])),
            y=labels,
        )
        sw = np.asarray([cw[label] for label in labels], dtype=np.float64)
        model.fit(features, labels, sample_weight=sw)
    else:
        model.fit(features, labels)
    return model


def compute_flipped_test_features(
    clean_dir: Path,
    normalized_test_dir: Path,
    exp04_dir: Path,
) -> np.ndarray:
    import tensorflow as tf

    test_ids = pd.read_csv(clean_dir / "ids/test_ids.csv")["image_id"].tolist()
    flipped = np.stack(
        [np.flip(np.load(normalized_test_dir / f"{img_id}.npy"), axis=1) for img_id in test_ids],
        axis=0,
    ).astype(np.float32)
    resnet = tf.keras.models.load_model(
        exp04_dir / "resnet50/models/feature_extractor.keras",
        compile=False,
    )
    densenet = tf.keras.models.load_model(
        exp04_dir / "densenet121/models/feature_extractor.keras",
        compile=False,
    )
    fused = np.concatenate(
        [
            resnet.predict(flipped, batch_size=32, verbose=0),
            densenet.predict(flipped, batch_size=32, verbose=0),
        ],
        axis=1,
    )
    norms = np.linalg.norm(fused, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (fused / norms).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run EXP12 controlled factorial ablation")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "exp12_revision2_validation.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for output directory defined in config YAML.",
    )
    parser.add_argument(
        "--normalized-test-dir",
        type=Path,
        default=ROOT / "outputs/EXP03/test/normalize",
        help="Directory containing preprocessed 224x224x3 normalized test .npy arrays.",
    )
    parser.add_argument(
        "--exp04-dir",
        type=Path,
        default=ROOT / "outputs/EXP04",
        help="Directory containing resnet50/ and densenet121/ feature_extractor.keras models.",
    )
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    clean_dir = ROOT / cfg["inputs"]["clean_features_dir"]
    splits_dir = ROOT / cfg["inputs"]["clean_splits_dir"]
    out_dir = args.output_dir if args.output_dir is not None else ROOT / cfg["output_dir"]

    if args.validate_only:
        required = [
            splits_dir / "train_ids.csv",
            splits_dir / "validation_ids.csv",
            splits_dir / "test_ids.csv",
            splits_dir / "split_provenance.json",
        ]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing clean split manifests: {missing}")
        print("EXP12 configuration and clean split manifests validated successfully.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["experiment"]["seed"])
    tx = np.load(clean_dir / "features/fused/train_features_l2.npy").astype(np.float32)
    ty = np.load(clean_dir / "labels/train_labels.npy").astype(np.int32)
    xx = np.load(clean_dir / "features/fused/test_features_l2.npy").astype(np.float32)
    xy = np.load(clean_dir / "labels/test_labels.npy").astype(np.int32)
    xx_flip = compute_flipped_test_features(clean_dir, args.normalized_test_dir, args.exp04_dir)

    bal_tx, bal_ty, full_counts = run_smoteenn_with_stage_counts(
        tx,
        ty,
        seed=seed,
        k_smote=int(cfg["smoteenn"]["smote_k_neighbors"]),
        k_enn=int(cfg["smoteenn"]["enn_n_neighbors"]),
        enn_sampling_strategy=str(cfg["smoteenn"]["enn_sampling_strategy"]),
    )
    fold_counts = compute_fold_smoteenn_counts(
        tx,
        ty,
        n_splits=int(cfg["statistics"]["cv_folds"]),
        seed=seed,
    )
    geometry = analyze_hypersphere_geometry(tx, bal_tx)

    factorial_probs: dict[str, np.ndarray] = {}
    factorial_metrics: dict[str, dict] = {}
    saved_final = ROOT / "outputs/final_model/model/lightgbm_cost_sensitive.pkl"

    for smt_flag, (X_use, y_use) in [(0, (tx, ty)), (1, (bal_tx, bal_ty))]:
        for w_flag in [0, 1]:
            if smt_flag == 1 and w_flag == 1 and saved_final.is_file():
                mdl = joblib.load(saved_final)
            else:
                mdl = fit_lightgbm(X_use, y_use, cfg["lightgbm"], seed=seed, cost_sensitive=bool(w_flag))
            p0 = mdl.predict_proba(xx)
            p1 = 0.5 * (p0 + mdl.predict_proba(xx_flip))
            for tta_flag, p_mat in [(0, p0), (1, p1)]:
                key = f"smt{smt_flag}_w{w_flag}_tta{tta_flag}"
                factorial_probs[key] = p_mat
                ev = evaluate_multiclass_probabilities(xy, p_mat)
                ev["bootstrap_ci95"] = bootstrap_confidence_intervals(
                    xy,
                    p_mat,
                    n_boot=int(cfg["statistics"]["ci_bootstraps"]),
                    seed=seed,
                )
                factorial_metrics[key] = ev

    n_paired = int(cfg["statistics"]["paired_bootstraps"])
    paired = {
        "proposed_smt1w1tta1_vs_matched_smt0w1tta1": paired_bootstrap_difference(
            xy, factorial_probs["smt1_w1_tta1"], factorial_probs["smt0_w1_tta1"], n_boot=n_paired, seed=seed
        ),
        "smt1w0tta0_vs_smt0w0tta0": paired_bootstrap_difference(
            xy, factorial_probs["smt1_w0_tta0"], factorial_probs["smt0_w0_tta0"], n_boot=n_paired, seed=seed
        ),
        "proposed_smt1w1tta1_vs_base_smt0w0tta0": paired_bootstrap_difference(
            xy, factorial_probs["smt1_w1_tta1"], factorial_probs["smt0_w0_tta0"], n_boot=n_paired, seed=seed
        ),
    }

    payload = {
        "smoteenn_full_train_counts": full_counts,
        "smoteenn_fold_counts": fold_counts,
        "hypersphere_geometry": geometry,
        "factorial_2x2x2": factorial_metrics,
        "paired_bootstrap_tests": paired,
    }
    out_json = out_dir / "exp12_ablation_summary.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved EXP12 summary to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
