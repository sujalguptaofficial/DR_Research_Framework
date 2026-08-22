"""
EXPERIMENT 1: Feature Dimensionality Reduction Before SMOTEENN
===============================================================
HYPOTHESIS: Removing near-zero variance features before SMOTEENN will produce
higher-quality synthetic samples, improving minority class boundaries.

METHODOLOGY:
- Apply variance threshold to remove dead dimensions
- Retrain SMOTEENN + LightGBM on reduced feature space
- Evaluate with TTA on test set
- Compare against baseline
"""
import os, json, sys, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# KERAS_HOME is set after ROOT is defined below
warnings.filterwarnings("ignore")

import numpy as np
import joblib
import tensorflow as tf
from pathlib import Path
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import EditedNearestNeighbours
import lightgbm as lgb
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent.parent
EXP05 = ROOT / "outputs/final_clean/EXP05"
OUT = ROOT / "experiments/FINAL_OPTIMIZATION_EXPERIMENTS/exp01_feature_reduction"
OUT.mkdir(parents=True, exist_ok=True)

def bootstrap_ci(y_true, y_pred, metric_fn, n=1000, ci=95):
    rng = np.random.RandomState(42)
    scores = []
    for _ in range(n):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        scores.append(metric_fn(y_true[idx], y_pred[idx]))
    scores = np.sort(scores)
    lo = np.percentile(scores, (100-ci)/2)
    hi = np.percentile(scores, 100-(100-ci)/2)
    return float(lo), float(hi)

def run_smoteenn(features, labels, seed=42):
    labels = np.asarray(labels, dtype=np.int32)
    counts = Counter(labels.tolist())
    singleton = {l: 2 for l, c in counts.items() if c == 1}
    smallest = min(max(c, 2) for c in counts.values())
    k = max(1, min(5, smallest - 1))
    src_f, src_l = features, labels
    if singleton:
        src_f, src_l = RandomOverSampler(
            sampling_strategy=singleton, random_state=seed
        ).fit_resample(src_f, src_l)
    sm_f, sm_l = SMOTE(
        sampling_strategy="not majority", k_neighbors=k, random_state=seed
    ).fit_resample(src_f, src_l)
    bal_f, bal_l = EditedNearestNeighbours(
        n_neighbors=3, kind_sel="all"
    ).fit_resample(sm_f, sm_l)
    return bal_f.astype(np.float32), bal_l.astype(np.int32)

def evaluate_with_tta(model, x_test_orig, x_test_flip, y_test):
    p1 = model.predict_proba(x_test_orig)
    p2 = model.predict_proba(x_test_flip)
    p_avg = (p1 + p2) / 2.0
    preds = p_avg.argmax(axis=1)
    acc = float(accuracy_score(y_test, preds))
    bal_acc = float(balanced_accuracy_score(y_test, preds))
    macro_f1 = float(f1_score(y_test, preds, average="macro"))
    weighted_f1 = float(f1_score(y_test, preds, average="weighted"))
    qwk = float(cohen_kappa_score(y_test, preds, weights="quadratic"))
    prec, rec, f1s, _ = precision_recall_fscore_support(y_test, preds)
    cm = confusion_matrix(y_test, preds)
    ci_qwk = bootstrap_ci(y_test, preds, lambda yt, yp: cohen_kappa_score(yt, yp, weights="quadratic"))
    ci_acc = bootstrap_ci(y_test, preds, accuracy_score)
    return {
        "accuracy": acc, "balanced_accuracy": bal_acc, "macro_f1": macro_f1,
        "weighted_f1": weighted_f1, "qwk": qwk,
        "ci_qwk": ci_qwk, "ci_acc": ci_acc,
        "per_class_precision": prec.tolist(),
        "per_class_recall": rec.tolist(),
        "per_class_f1": f1s.tolist(),
        "confusion_matrix": cm.tolist()
    }

print("=" * 80)
print("EXPERIMENT 1: Feature Dimensionality Reduction")
print("=" * 80)

# Load data
train_feat = np.load(EXP05 / "features/fused/train_features_l2.npy")
val_feat = np.load(EXP05 / "features/fused/validation_features_l2.npy")
test_feat = np.load(EXP05 / "features/fused/test_features_l2.npy")
train_labels = np.load(EXP05 / "labels/train_labels.npy")
val_labels = np.load(EXP05 / "labels/validation_labels.npy")
test_labels = np.load(EXP05 / "labels/test_labels.npy")

import pandas as pd
test_ids = pd.read_csv(EXP05 / "ids/test_ids.csv")["image_id"].values

# Generate flipped test features
print("Generating flipped test features for TTA...")
flipped_images = []
for img_id in test_ids:
    arr = np.load(ROOT / f"outputs/EXP03/test/normalize/{img_id}.npy")
    flipped_images.append(np.flip(arr, axis=1))
flipped_images = np.array(flipped_images, dtype=np.float32)

resnet = tf.keras.models.load_model(ROOT / "outputs/EXP04/resnet50/models/feature_extractor.keras", compile=False)
densenet = tf.keras.models.load_model(ROOT / "outputs/EXP04/densenet121/models/feature_extractor.keras", compile=False)
f_res_flip = resnet.predict(flipped_images, batch_size=32, verbose=0)
f_dense_flip = densenet.predict(flipped_images, batch_size=32, verbose=0)
f_fused_flip = np.concatenate([f_res_flip, f_dense_flip], axis=1)
norms = np.linalg.norm(f_fused_flip, axis=1, keepdims=True)
norms[norms == 0] = 1
test_feat_flip_full = f_fused_flip / norms

# Test multiple variance thresholds
thresholds = [1e-6, 1e-5, 1e-4, 5e-4]
results = {}

for thresh in thresholds:
    print(f"\n--- Variance Threshold: {thresh} ---")
    selector = VarianceThreshold(threshold=thresh)
    selector.fit(train_feat)
    
    train_red = selector.transform(train_feat).astype(np.float32)
    val_red = selector.transform(val_feat).astype(np.float32)
    test_red = selector.transform(test_feat).astype(np.float32)
    test_flip_red = selector.transform(test_feat_flip_full).astype(np.float32)
    
    n_selected = train_red.shape[1]
    print(f"  Features selected: {n_selected} / 3072 ({100*n_selected/3072:.1f}%)")
    
    # SMOTEENN on reduced features
    bal_f, bal_l = run_smoteenn(train_red, train_labels)
    print(f"  SMOTEENN: {len(train_labels)} -> {len(bal_l)} samples")
    
    # Train LightGBM with same default params
    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=5, n_estimators=300,
        learning_rate=0.03, num_leaves=31, max_depth=-1,
        min_child_samples=20, subsample=1.0, colsample_bytree=1.0,
        reg_alpha=0.0, reg_lambda=0.0, random_state=42,
        deterministic=True, force_col_wise=True, verbose=-1
    )
    model.fit(bal_f, bal_l)
    
    metrics = evaluate_with_tta(model, test_red, test_flip_red, test_labels)
    results[f"thresh_{thresh}"] = {
        "threshold": thresh,
        "n_features": n_selected,
        **metrics
    }
    
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Macro F1: {metrics['macro_f1']:.4f}")
    print(f"  QWK:      {metrics['qwk']:.4f}")
    print(f"  Bal Acc:  {metrics['balanced_accuracy']:.4f}")
    print(f"  Per-class recall: {[f'{r:.3f}' for r in metrics['per_class_recall']]}")

with open(OUT / "results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nExperiment 1 complete.")
