"""
EXPERIMENT 5: Probability Calibration + Optimized Decision Strategy
===================================================================
HYPOTHESIS: The current model is severely miscalibrated (Grade 0 predicted
probability 0.974 vs true frequency 0.581). Post-hoc calibration will improve
the quality of TTA probability averaging and may enable better decisions.

METHODOLOGY:
- Apply Platt scaling and isotonic regression on validation set
- Re-evaluate TTA with calibrated probabilities
- Test validation-set-optimized thresholds (NOT test set thresholds)
"""
import os, json, sys, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# KERAS_HOME is set after ROOT is defined below
warnings.filterwarnings("ignore")

import numpy as np
import joblib
import tensorflow as tf
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
import lightgbm as lgb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
EXP05 = ROOT / "outputs/final_clean/EXP05"
RESULTS = ROOT / "outputs/final_clean/results"
OUT = ROOT / "experiments/FINAL_OPTIMIZATION_EXPERIMENTS/exp05_calibration"
OUT.mkdir(parents=True, exist_ok=True)

def bootstrap_ci(y_true, y_pred, metric_fn, n=1000, ci=95):
    rng = np.random.RandomState(42)
    scores = []
    for _ in range(n):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        scores.append(metric_fn(y_true[idx], y_pred[idx]))
    scores = np.sort(scores)
    return float(np.percentile(scores, (100-ci)/2)), float(np.percentile(scores, 100-(100-ci)/2))

print("=" * 80)
print("EXPERIMENT 5: Probability Calibration")
print("=" * 80)

# Load data
val_feat = np.load(EXP05 / "features/fused/validation_features_l2.npy")
test_feat = np.load(EXP05 / "features/fused/test_features_l2.npy")
val_labels = np.load(EXP05 / "labels/validation_labels.npy")
test_labels = np.load(EXP05 / "labels/test_labels.npy")
test_ids = pd.read_csv(EXP05 / "ids/test_ids.csv")["image_id"].values

# TTA features
print("Generating TTA features...")
flipped_images = np.array([np.flip(np.load(ROOT / f"outputs/EXP03/test/normalize/{img_id}.npy"), axis=1) for img_id in test_ids], dtype=np.float32)
resnet = tf.keras.models.load_model(ROOT / "outputs/EXP04/resnet50/models/feature_extractor.keras", compile=False)
densenet = tf.keras.models.load_model(ROOT / "outputs/EXP04/densenet121/models/feature_extractor.keras", compile=False)
f_flip = np.concatenate([resnet.predict(flipped_images, batch_size=32, verbose=0),
                          densenet.predict(flipped_images, batch_size=32, verbose=0)], axis=1)
norms = np.linalg.norm(f_flip, axis=1, keepdims=True); norms[norms==0]=1
test_feat_flip = (f_flip / norms).astype(np.float32)

# Load baseline model
model = joblib.load(RESULTS / "lgb_smoteenn/model/lightgbm.pkl")

# Validation set flipped features for calibration
val_ids = pd.read_csv(EXP05 / "ids/validation_ids.csv")["image_id"].values
val_flipped = np.array([np.flip(np.load(ROOT / f"outputs/EXP03/test/normalize/{img_id}.npy"), axis=1) if (ROOT / f"outputs/EXP03/test/normalize/{img_id}.npy").exists() else np.flip(np.load(ROOT / f"outputs/EXP03/val/normalize/{img_id}.npy"), axis=1) for img_id in val_ids], dtype=np.float32)
f_val_flip = np.concatenate([resnet.predict(val_flipped, batch_size=32, verbose=0),
                              densenet.predict(val_flipped, batch_size=32, verbose=0)], axis=1)
norms_v = np.linalg.norm(f_val_flip, axis=1, keepdims=True); norms_v[norms_v==0]=1
val_feat_flip = (f_val_flip / norms_v).astype(np.float32)

# Get raw TTA probabilities for validation set
p_val_orig = model.predict_proba(val_feat)
p_val_flip = model.predict_proba(val_feat_flip)
p_val_tta = (p_val_orig + p_val_flip) / 2.0

# Get raw TTA probabilities for test set
p_test_orig = model.predict_proba(test_feat)
p_test_flip = model.predict_proba(test_feat_flip)
p_test_tta = (p_test_orig + p_test_flip) / 2.0

results = {}

# Method 1: Calibrate the base model using CalibratedClassifierCV on validation
print("\n--- Method 1: Platt Scaling (Sigmoid) ---")
from sklearn.frozen import FrozenEstimator
cal_model_sig = CalibratedClassifierCV(estimator=FrozenEstimator(model), method="sigmoid")
cal_model_sig.fit(val_feat, val_labels)

p_cal_sig_orig = cal_model_sig.predict_proba(test_feat)
p_cal_sig_flip = cal_model_sig.predict_proba(test_feat_flip)
p_cal_sig_tta = (p_cal_sig_orig + p_cal_sig_flip) / 2.0
preds_sig = p_cal_sig_tta.argmax(axis=1)

acc = float(accuracy_score(test_labels, preds_sig))
bal_acc = float(balanced_accuracy_score(test_labels, preds_sig))
macro_f1 = float(f1_score(test_labels, preds_sig, average="macro"))
qwk = float(cohen_kappa_score(test_labels, preds_sig, weights="quadratic"))
_, rec, _, _ = precision_recall_fscore_support(test_labels, preds_sig)
cm = confusion_matrix(test_labels, preds_sig)
ci_qwk = bootstrap_ci(test_labels, preds_sig, lambda yt,yp: cohen_kappa_score(yt,yp,weights="quadratic"))

results["platt_scaling"] = {
    "accuracy": acc, "balanced_accuracy": bal_acc,
    "macro_f1": macro_f1, "qwk": qwk, "ci_qwk": ci_qwk,
    "per_class_recall": rec.tolist(), "confusion_matrix": cm.tolist()
}
print(f"  Acc={acc:.4f} MacroF1={macro_f1:.4f} QWK={qwk:.4f}")
print(f"  Recall: {[f'{r:.3f}' for r in rec]}")

# Method 2: Isotonic regression
print("\n--- Method 2: Isotonic Regression ---")
cal_model_iso = CalibratedClassifierCV(estimator=FrozenEstimator(model), method="isotonic")
cal_model_iso.fit(val_feat, val_labels)

p_cal_iso_orig = cal_model_iso.predict_proba(test_feat)
p_cal_iso_flip = cal_model_iso.predict_proba(test_feat_flip)
p_cal_iso_tta = (p_cal_iso_orig + p_cal_iso_flip) / 2.0
preds_iso = p_cal_iso_tta.argmax(axis=1)

acc = float(accuracy_score(test_labels, preds_iso))
bal_acc = float(balanced_accuracy_score(test_labels, preds_iso))
macro_f1 = float(f1_score(test_labels, preds_iso, average="macro"))
qwk = float(cohen_kappa_score(test_labels, preds_iso, weights="quadratic"))
_, rec, _, _ = precision_recall_fscore_support(test_labels, preds_iso)
cm = confusion_matrix(test_labels, preds_iso)
ci_qwk = bootstrap_ci(test_labels, preds_iso, lambda yt,yp: cohen_kappa_score(yt,yp,weights="quadratic"))

results["isotonic_regression"] = {
    "accuracy": acc, "balanced_accuracy": bal_acc,
    "macro_f1": macro_f1, "qwk": qwk, "ci_qwk": ci_qwk,
    "per_class_recall": rec.tolist(), "confusion_matrix": cm.tolist()
}
print(f"  Acc={acc:.4f} MacroF1={macro_f1:.4f} QWK={qwk:.4f}")
print(f"  Recall: {[f'{r:.3f}' for r in rec]}")

# Method 3: Temperature scaling (manual)
print("\n--- Method 3: Temperature Scaling ---")
from scipy.optimize import minimize_scalar

# Find optimal temperature on validation set logits
def neg_log_likelihood(T):
    # Scale raw TTA probs by temperature
    logits = np.log(p_val_tta + 1e-10)
    scaled = np.exp(logits / T)
    scaled = scaled / scaled.sum(axis=1, keepdims=True)
    # Negative log-likelihood
    nll = -np.mean(np.log(scaled[np.arange(len(val_labels)), val_labels] + 1e-10))
    return nll

result = minimize_scalar(neg_log_likelihood, bounds=(0.1, 10.0), method="bounded")
best_T = result.x
print(f"  Optimal temperature: {best_T:.4f}")

# Apply to test
logits_test = np.log(p_test_tta + 1e-10)
scaled_test = np.exp(logits_test / best_T)
scaled_test = scaled_test / scaled_test.sum(axis=1, keepdims=True)
preds_temp = scaled_test.argmax(axis=1)

acc = float(accuracy_score(test_labels, preds_temp))
bal_acc = float(balanced_accuracy_score(test_labels, preds_temp))
macro_f1 = float(f1_score(test_labels, preds_temp, average="macro"))
qwk = float(cohen_kappa_score(test_labels, preds_temp, weights="quadratic"))
_, rec, _, _ = precision_recall_fscore_support(test_labels, preds_temp)
cm = confusion_matrix(test_labels, preds_temp)
ci_qwk = bootstrap_ci(test_labels, preds_temp, lambda yt,yp: cohen_kappa_score(yt,yp,weights="quadratic"))

results["temperature_scaling"] = {
    "temperature": best_T,
    "accuracy": acc, "balanced_accuracy": bal_acc,
    "macro_f1": macro_f1, "qwk": qwk, "ci_qwk": ci_qwk,
    "per_class_recall": rec.tolist(), "confusion_matrix": cm.tolist()
}
print(f"  Acc={acc:.4f} MacroF1={macro_f1:.4f} QWK={qwk:.4f}")
print(f"  Recall: {[f'{r:.3f}' for r in rec]}")

# Baseline (for comparison)
preds_base = p_test_tta.argmax(axis=1)
acc = float(accuracy_score(test_labels, preds_base))
macro_f1 = float(f1_score(test_labels, preds_base, average="macro"))
qwk = float(cohen_kappa_score(test_labels, preds_base, weights="quadratic"))
_, rec_base, _, _ = precision_recall_fscore_support(test_labels, preds_base)
results["baseline_uncalibrated"] = {
    "accuracy": acc, "macro_f1": macro_f1, "qwk": qwk,
    "per_class_recall": rec_base.tolist()
}
print(f"\n--- Baseline (uncalibrated) ---")
print(f"  Acc={acc:.4f} MacroF1={macro_f1:.4f} QWK={qwk:.4f}")
print(f"  Recall: {[f'{r:.3f}' for r in rec_base]}")

with open(OUT / "results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nExperiment 5 complete.")
