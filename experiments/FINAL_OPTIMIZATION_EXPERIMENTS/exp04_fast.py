"""
EXPERIMENT 4 (FAST): Feature Reduction + Cost-Sensitive Combined Pipeline
========================================================================
HYPOTHESIS: Combining the best feature reduction threshold (1e-6) from Exp 1 
with cost-sensitive learning (class_weight='balanced') from Exp 3 will yield 
synergistic improvements.

METHODOLOGY:
- Apply VarianceThreshold(1e-6)
- Train LightGBM with class_weight='balanced'
- Fold-local SMOTEENN on reduced features
- Final evaluation with TTA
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
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import EditedNearestNeighbours
import lightgbm as lgb
from collections import Counter
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
EXP05 = ROOT / "outputs/final_clean/EXP05"
OUT = ROOT / "experiments/FINAL_OPTIMIZATION_EXPERIMENTS/exp04_fast"
OUT.mkdir(parents=True, exist_ok=True)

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

def bootstrap_ci(y_true, y_pred, metric_fn, n=1000, ci=95):
    rng = np.random.RandomState(42)
    scores = []
    for _ in range(n):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        scores.append(metric_fn(y_true[idx], y_pred[idx]))
    scores = np.sort(scores)
    return float(np.percentile(scores, (100-ci)/2)), float(np.percentile(scores, 100-(100-ci)/2))

print("=" * 80)
print("EXPERIMENT 4 (FAST): Feature Reduction + Cost-Sensitive")
print("=" * 80)

train_feat = np.load(EXP05 / "features/fused/train_features_l2.npy")
test_feat = np.load(EXP05 / "features/fused/test_features_l2.npy")
train_labels = np.load(EXP05 / "labels/train_labels.npy")
test_labels = np.load(EXP05 / "labels/test_labels.npy")
test_ids = pd.read_csv(EXP05 / "ids/test_ids.csv")["image_id"].values

print("Generating TTA features...")
flipped_images = np.array([np.flip(np.load(ROOT / f"outputs/EXP03/test/normalize/{img_id}.npy"), axis=1) for img_id in test_ids], dtype=np.float32)
resnet = tf.keras.models.load_model(ROOT / "outputs/EXP04/resnet50/models/feature_extractor.keras", compile=False)
densenet = tf.keras.models.load_model(ROOT / "outputs/EXP04/densenet121/models/feature_extractor.keras", compile=False)
f_flip = np.concatenate([resnet.predict(flipped_images, batch_size=32, verbose=0),
                          densenet.predict(flipped_images, batch_size=32, verbose=0)], axis=1)
norms = np.linalg.norm(f_flip, axis=1, keepdims=True); norms[norms==0]=1
test_feat_flip_full = (f_flip / norms).astype(np.float32)

thresh = 1e-6
print(f"\nVariance Threshold: {thresh}")
selector = VarianceThreshold(threshold=thresh)
selector.fit(train_feat)
train_red = selector.transform(train_feat).astype(np.float32)
test_red = selector.transform(test_feat).astype(np.float32)
test_flip_red = selector.transform(test_feat_flip_full).astype(np.float32)

n_sel = train_red.shape[1]
print(f"Features: {n_sel} / 3072")

print("\nTraining final model...")
bal_f, bal_l = run_smoteenn(train_red, train_labels)
final_model = lgb.LGBMClassifier(
    objective="multiclass", num_class=5,
    random_state=42, deterministic=True, force_col_wise=True,
    verbose=-1, class_weight='balanced'
)
final_model.fit(bal_f, bal_l)

p_orig = final_model.predict_proba(test_red)
p_flip = final_model.predict_proba(test_flip_red)
p_tta = (p_orig + p_flip) / 2.0
preds = p_tta.argmax(axis=1)

acc = float(accuracy_score(test_labels, preds))
bal_acc = float(balanced_accuracy_score(test_labels, preds))
macro_f1 = float(f1_score(test_labels, preds, average="macro"))
weighted_f1 = float(f1_score(test_labels, preds, average="weighted"))
qwk = float(cohen_kappa_score(test_labels, preds, weights="quadratic"))
prec, rec, f1s, _ = precision_recall_fscore_support(test_labels, preds)
cm = confusion_matrix(test_labels, preds)

ci_qwk = bootstrap_ci(test_labels, preds, lambda yt,yp: cohen_kappa_score(yt,yp,weights="quadratic"))
ci_acc = bootstrap_ci(test_labels, preds, accuracy_score)

results = {
    "threshold": thresh, "n_features": n_sel,
    "accuracy": acc, "balanced_accuracy": bal_acc,
    "macro_f1": macro_f1, "weighted_f1": weighted_f1, "qwk": qwk,
    "ci_qwk": ci_qwk, "ci_acc": ci_acc,
    "per_class_precision": prec.tolist(),
    "per_class_recall": rec.tolist(),
    "per_class_f1": f1s.tolist(),
    "confusion_matrix": cm.tolist()
}

print(f"Test: Acc={acc:.4f} MacroF1={macro_f1:.4f} QWK={qwk:.4f}")
print(f"Recall: {[f'{r:.3f}' for r in rec]}")

with open(OUT / "results.json", "w") as f:
    json.dump(results, f, indent=2)

joblib.dump(final_model, OUT / f"model_fast.pkl")
joblib.dump(selector, OUT / f"selector_fast.pkl")

print("\nExperiment 4 (FAST) complete.")
