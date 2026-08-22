"""
Run final inference with Test-Time Augmentation (TTA).

Pipeline:
  1. Load test features (original) from clean EXP05
  2. Generate horizontally-flipped test images → extract features → L2 normalize
  3. Load trained cost-sensitive LightGBM model
  4. Average prediction probabilities from original + flipped features
  5. Compute all metrics and bootstrap confidence intervals
  6. Save results to outputs/final_model/results/
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    cohen_kappa_score, f1_score, precision_recall_fscore_support,
)
from tqdm import tqdm

# Suppress TF warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

ROOT = Path(__file__).resolve().parent.parent

# Configure Keras cache inside the project
keras_cache = ROOT / ".keras_config"
if keras_cache.is_dir():
    os.environ["KERAS_HOME"] = str(keras_cache)

import tensorflow as tf  # noqa: E402  (must come after env var)

CLEAN_EXP05 = ROOT / "outputs" / "final_clean" / "EXP05"
FINAL_OUT = ROOT / "outputs" / "final_model"
FINAL_OUT.mkdir(parents=True, exist_ok=True)
(FINAL_OUT / "results").mkdir(exist_ok=True)


def bootstrap_metric(y_true, y_pred, metric_fn, n_bootstraps=1000, ci=95):
    """Compute bootstrap confidence interval for a metric function."""
    rng = np.random.RandomState(42)
    indices = np.arange(len(y_true))
    scores = []
    for _ in range(n_bootstraps):
        sample = rng.choice(indices, size=len(indices), replace=True)
        scores.append(metric_fn(y_true[sample], y_pred[sample]))
    scores = np.sort(scores)
    lower = float(np.percentile(scores, (100 - ci) / 2))
    upper = float(np.percentile(scores, 100 - (100 - ci) / 2))
    return [lower, upper]


def main():
    # 1. Load test data
    print("1. Loading test features and labels...")
    test_ids = pd.read_csv(CLEAN_EXP05 / "ids/test_ids.csv")["image_id"].values
    y_test = np.load(CLEAN_EXP05 / "labels/test_labels.npy")
    x_test_orig = np.load(CLEAN_EXP05 / "features/fused/test_features_l2.npy")
    print(f"   Test set: {len(y_test)} samples, feature dim={x_test_orig.shape[1]}")

    # 2. Generate flipped features for TTA
    print("2. Generating test-time augmented features (horizontal flip)...")
    flipped_images = []
    for img_id in tqdm(test_ids, desc="Loading flipped images"):
        arr = np.load(ROOT / f"outputs/EXP03/test/normalize/{img_id}.npy")
        flipped_images.append(np.flip(arr, axis=1))
    flipped_images = np.array(flipped_images, dtype=np.float32)

    resnet = tf.keras.models.load_model(
        ROOT / "outputs/EXP04/resnet50/models/feature_extractor.keras", compile=False
    )
    densenet = tf.keras.models.load_model(
        ROOT / "outputs/EXP04/densenet121/models/feature_extractor.keras", compile=False
    )

    f_res_flip = resnet.predict(flipped_images, batch_size=32, verbose=0)
    f_dense_flip = densenet.predict(flipped_images, batch_size=32, verbose=0)
    f_fused_flip = np.concatenate([f_res_flip, f_dense_flip], axis=1)

    norms = np.linalg.norm(f_fused_flip, axis=1, keepdims=True)
    norms[norms == 0] = 1
    x_test_flip = f_fused_flip / norms

    # 3. Load trained model
    print("3. Loading cost-sensitive LightGBM model...")
    model_path = ROOT / "outputs/final_model/model/lightgbm_cost_sensitive.pkl"
    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}", file=sys.stderr)
        print("Run scripts/train_final_model.py first.", file=sys.stderr)
        sys.exit(1)
    model = joblib.load(model_path)

    # 4. TTA: average probabilities
    print("4. Computing TTA predictions...")
    p_orig = model.predict_proba(x_test_orig)
    p_flip = model.predict_proba(x_test_flip)
    p_tta = (p_orig + p_flip) / 2.0
    preds_tta = p_tta.argmax(axis=1)

    # 5. Compute metrics
    print("5. Computing metrics...")
    acc = float(accuracy_score(y_test, preds_tta))
    bal_acc = float(balanced_accuracy_score(y_test, preds_tta))
    macro_f1 = float(f1_score(y_test, preds_tta, average="macro"))
    weighted_f1 = float(f1_score(y_test, preds_tta, average="weighted"))
    qwk = float(cohen_kappa_score(y_test, preds_tta, weights="quadratic"))
    cm = confusion_matrix(y_test, preds_tta).tolist()

    precision, recall, fscore, _ = precision_recall_fscore_support(
        y_test, preds_tta, zero_division=0
    )

    ci_qwk = bootstrap_metric(
        y_test, preds_tta,
        lambda yt, yp: cohen_kappa_score(yt, yp, weights="quadratic"),
    )
    ci_acc = bootstrap_metric(y_test, preds_tta, accuracy_score)

    results = {
        "model": "ResNet50 + DenseNet121 + SMOTEENN + LightGBM (balanced sample weights) + TTA",
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "qwk": qwk,
        "bootstrap_ci_95": {
            "qwk": ci_qwk,
            "accuracy": ci_acc,
        },
        "confusion_matrix": cm,
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1_score": fscore.tolist(),
        },
    }

    # 6. Save
    out_path = FINAL_OUT / "results/final_metrics.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    np.save(FINAL_OUT / "results/test_probabilities.npy", p_tta)
    np.save(FINAL_OUT / "results/test_labels.npy", y_test)

    print(f"\n6. Results saved to {out_path}")
    print(json.dumps(results, indent=2))
    print("\nInference complete.")


if __name__ == "__main__":
    main()
