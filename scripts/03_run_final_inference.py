"""Step 03: Run final holdout inference with two-view horizontal-flip TTA.

Pipeline:
  1. Load clean test embeddings (N=339) from outputs/final_clean/EXP05.
  2. Horizontally flip normalized test images, extract dual-CNN embeddings, and L2-normalize.
  3. Load the trained cost-sensitive LightGBM meta-learner.
  4. Average predicted class probabilities across original and flipped views.
  5. Compute overall metrics, per-class metrics (including G-Mean and ROC-AUC), and 95% bootstrap CIs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
ROOT = Path(__file__).resolve().parent.parent
keras_cache = ROOT / ".keras_config"
if keras_cache.is_dir():
    os.environ["KERAS_HOME"] = str(keras_cache)

CLEAN_EXP05 = ROOT / "outputs" / "final_clean" / "EXP05"
FINAL_OUT = ROOT / "outputs" / "final_model"


def g_mean_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _, rec, _, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3, 4],
        zero_division=0,
    )
    return float(np.prod(rec) ** 0.2)


def bootstrap_metric(y_true: np.ndarray, y_pred: np.ndarray, metric_fn, n_bootstraps: int = 1000, ci: int = 95) -> list[float]:
    """Compute a non-parametric percentile bootstrap confidence interval."""
    rng = np.random.RandomState(42)
    indices = np.arange(len(y_true))
    scores = []
    for _ in range(n_bootstraps):
        sample = rng.choice(indices, size=len(indices), replace=True)
        scores.append(metric_fn(y_true[sample], y_pred[sample]))
    arr = np.sort(np.asarray(scores, dtype=np.float64))
    lower = float(np.percentile(arr, (100 - ci) / 2))
    upper = float(np.percentile(arr, 100 - (100 - ci) / 2))
    return [lower, upper]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run holdout inference with two-view horizontal-flip TTA and 95% bootstrap CIs."
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=CLEAN_EXP05,
        help="Directory containing clean test IDs, labels, and L2-normalized embeddings.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional explicit path to lightgbm_cost_sensitive.pkl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=FINAL_OUT,
        help="Output directory for holdout metrics and test probability arrays.",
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    features_dir = args.features_dir
    out_dir = args.output_dir

    if args.model_path is not None:
        model_path = args.model_path
    elif (out_dir / "model/lightgbm_cost_sensitive.pkl").is_file():
        model_path = out_dir / "model/lightgbm_cost_sensitive.pkl"
    else:
        model_path = FINAL_OUT / "model/lightgbm_cost_sensitive.pkl"

    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}. Run scripts/02_train_final_model.py first.", file=sys.stderr)
        return 1

    import tensorflow as tf

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)

    test_ids = pd.read_csv(features_dir / "ids/test_ids.csv")["image_id"].values
    y_test = np.load(features_dir / "labels/test_labels.npy").astype(np.int32)
    x_test_orig = np.load(features_dir / "features/fused/test_features_l2.npy").astype(np.float32)

    flipped_images = np.stack(
        [np.flip(np.load(args.normalized_test_dir / f"{img_id}.npy"), axis=1) for img_id in test_ids],
        axis=0,
    ).astype(np.float32)

    resnet = tf.keras.models.load_model(
        args.exp04_dir / "resnet50/models/feature_extractor.keras",
        compile=False,
    )
    densenet = tf.keras.models.load_model(
        args.exp04_dir / "densenet121/models/feature_extractor.keras",
        compile=False,
    )

    t_cnn0 = time.perf_counter()
    f_res_flip = resnet.predict(flipped_images, batch_size=32, verbose=0)
    f_dense_flip = densenet.predict(flipped_images, batch_size=32, verbose=0)
    cnn_flip_seconds = time.perf_counter() - t_cnn0

    f_fused_flip = np.concatenate([f_res_flip, f_dense_flip], axis=1)
    norms = np.linalg.norm(f_fused_flip, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    x_test_flip = (f_fused_flip / norms).astype(np.float32)

    model = joblib.load(model_path)

    t_lgb0 = time.perf_counter()
    p_orig = model.predict_proba(x_test_orig)
    p_flip = model.predict_proba(x_test_flip)
    p_tta = 0.5 * (p_orig + p_flip)
    lgb_tta_seconds = time.perf_counter() - t_lgb0
    preds_tta = p_tta.argmax(axis=1)

    oh = label_binarize(y_test, classes=np.arange(5))
    per_class_auc = [float(roc_auc_score(oh[:, c], p_tta[:, c])) for c in range(5)]
    precision, recall, fscore, _ = precision_recall_fscore_support(
        y_test,
        preds_tta,
        labels=[0, 1, 2, 3, 4],
        zero_division=0,
    )

    results = {
        "model": "ResNet50 + DenseNet121 + SMOTEENN + LightGBM (balanced sample weights) + TTA",
        "n_test": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, preds_tta)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, preds_tta)),
        "macro_f1": float(f1_score(y_test, preds_tta, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, preds_tta, average="weighted", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_test, preds_tta, weights="quadratic")),
        "g_mean": g_mean_score(y_test, preds_tta),
        "macro_roc_auc": float(np.mean(per_class_auc)),
        "weighted_roc_auc": float(roc_auc_score(oh, p_tta, average="weighted")),
        "bootstrap_ci_95": {
            "accuracy": bootstrap_metric(y_test, preds_tta, accuracy_score),
            "macro_f1": bootstrap_metric(
                y_test,
                preds_tta,
                lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
            ),
            "weighted_f1": bootstrap_metric(
                y_test,
                preds_tta,
                lambda yt, yp: f1_score(yt, yp, average="weighted", zero_division=0),
            ),
            "balanced_accuracy": bootstrap_metric(y_test, preds_tta, balanced_accuracy_score),
            "g_mean": bootstrap_metric(y_test, preds_tta, g_mean_score),
            "qwk": bootstrap_metric(
                y_test,
                preds_tta,
                lambda yt, yp: cohen_kappa_score(yt, yp, weights="quadratic"),
            ),
        },
        "confusion_matrix": confusion_matrix(y_test, preds_tta, labels=[0, 1, 2, 3, 4]).tolist(),
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1_score": fscore.tolist(),
            "roc_auc": per_class_auc,
        },
        "timing_seconds": {
            "dual_cnn_tta_pass": cnn_flip_seconds,
            "lightgbm_two_view_prediction": lgb_tta_seconds,
        },
    }

    out_path = out_dir / "results/final_metrics.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    np.save(out_dir / "results/test_probabilities.npy", p_tta)
    np.save(out_dir / "results/test_labels.npy", y_test)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
