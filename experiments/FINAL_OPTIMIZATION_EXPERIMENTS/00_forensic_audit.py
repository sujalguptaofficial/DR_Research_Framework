"""
PHASE 1: Complete Pipeline Forensic Audit
Analyzes dataset, features, SMOTEENN, LightGBM, and error patterns.
"""
import os, json, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# KERAS_HOME is set after ROOT is defined below
import numpy as np
import joblib
from pathlib import Path
from collections import Counter
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             cohen_kappa_score, confusion_matrix, 
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parent.parent.parent
EXP05 = ROOT / "outputs/final_clean/EXP05"
RESULTS = ROOT / "outputs/final_clean/results"

print("=" * 80)
print("PHASE 1: COMPLETE PIPELINE FORENSIC AUDIT")
print("=" * 80)

# ── 1. DATASET ANALYSIS ──
print("\n1. DATASET ANALYSIS")
print("-" * 40)

train_labels = np.load(EXP05 / "labels/train_labels.npy")
val_labels = np.load(EXP05 / "labels/validation_labels.npy")
test_labels = np.load(EXP05 / "labels/test_labels.npy")

for name, labels in [("Train", train_labels), ("Validation", val_labels), ("Test", test_labels)]:
    counts = Counter(labels.tolist())
    total = len(labels)
    print(f"\n{name} Set (n={total}):")
    for grade in range(5):
        c = counts.get(grade, 0)
        print(f"  Grade {grade}: {c:>5d} ({100*c/total:5.1f}%)")

# Imbalance ratio
train_counts = Counter(train_labels.tolist())
majority = max(train_counts.values())
minority = min(train_counts.values())
print(f"\nTrain imbalance ratio (minority/majority): {minority/majority:.4f}")
print(f"Train majority class: Grade {max(train_counts, key=train_counts.get)} ({majority})")
print(f"Train minority class: Grade {min(train_counts, key=train_counts.get)} ({minority})")

# ── 2. FEATURE ANALYSIS ──
print("\n\n2. FEATURE SPACE ANALYSIS")
print("-" * 40)

train_feat = np.load(EXP05 / "features/fused/train_features_l2.npy")
val_feat = np.load(EXP05 / "features/fused/validation_features_l2.npy")
test_feat = np.load(EXP05 / "features/fused/test_features_l2.npy")

print(f"Train features shape: {train_feat.shape}")
print(f"Val features shape:   {val_feat.shape}")
print(f"Test features shape:  {test_feat.shape}")
print(f"Feature dimension:    {train_feat.shape[1]}")
print(f"Feature dtype:        {train_feat.dtype}")
print(f"Train L2 norms - mean: {np.linalg.norm(train_feat, axis=1).mean():.4f}, "
      f"std: {np.linalg.norm(train_feat, axis=1).std():.4f}")

# Feature statistics per class
print("\nPer-class feature statistics (mean L2 norm):")
for grade in range(5):
    mask = train_labels == grade
    if mask.sum() > 0:
        norms = np.linalg.norm(train_feat[mask], axis=1)
        print(f"  Grade {grade}: mean_norm={norms.mean():.4f}, std={norms.std():.4f}, n={mask.sum()}")

# Feature variance analysis
print("\nFeature variance analysis:")
var_per_dim = np.var(train_feat, axis=0)
print(f"  Total feature dims: {len(var_per_dim)}")
print(f"  Near-zero variance dims (<1e-6): {(var_per_dim < 1e-6).sum()}")
print(f"  Low variance dims (<1e-4): {(var_per_dim < 1e-4).sum()}")
print(f"  Mean variance: {var_per_dim.mean():.6f}")
print(f"  Median variance: {np.median(var_per_dim):.6f}")

# Inter-class separability (simple centroid distance)
print("\nInter-class centroid distances (L2):")
centroids = {}
for grade in range(5):
    mask = train_labels == grade
    if mask.sum() > 0:
        centroids[grade] = train_feat[mask].mean(axis=0)

for i in range(5):
    for j in range(i+1, 5):
        if i in centroids and j in centroids:
            dist = np.linalg.norm(centroids[i] - centroids[j])
            print(f"  Grade {i} vs Grade {j}: {dist:.4f}")

# ── 3. SMOTEENN ANALYSIS ──
print("\n\n3. SMOTEENN ANALYSIS")
print("-" * 40)

smoteenn_reports = ROOT / "outputs/final_clean/EXP05/reports"
if smoteenn_reports.exists():
    for f in sorted(smoteenn_reports.iterdir()):
        if f.suffix == ".json":
            print(f"\n  Report: {f.name}")
            try:
                data = json.loads(f.read_text())
                print(f"    {json.dumps(data, indent=4)[:500]}")
            except:
                pass

# Check if we can find SMOTEENN outputs
smoteenn_out = ROOT / "outputs/final_clean/results/lgb_smoteenn"
if smoteenn_out.exists():
    for item in sorted(smoteenn_out.rglob("*")):
        if item.is_file():
            print(f"  {item.relative_to(smoteenn_out)} ({item.stat().st_size} bytes)")

# ── 4. LIGHTGBM ANALYSIS ──
print("\n\n4. LIGHTGBM MODEL ANALYSIS")
print("-" * 40)

lgb_model_path = RESULTS / "lgb_smoteenn/model/lightgbm.pkl"
if lgb_model_path.exists():
    model = joblib.load(lgb_model_path)
    print(f"Model type: {type(model).__name__}")
    print(f"n_estimators: {model.n_estimators}")
    print(f"learning_rate: {model.learning_rate}")
    print(f"num_leaves: {model.num_leaves}")
    print(f"max_depth: {model.max_depth}")
    print(f"min_child_samples: {model.min_child_samples}")
    print(f"subsample: {model.subsample}")
    print(f"colsample_bytree: {model.colsample_bytree}")
    print(f"reg_alpha: {model.reg_alpha}")
    print(f"reg_lambda: {model.reg_lambda}")
    
    # Feature importances
    importances = model.feature_importances_
    print(f"\nFeature importance analysis:")
    print(f"  Total features: {len(importances)}")
    print(f"  Zero-importance features: {(importances == 0).sum()}")
    print(f"  Top-10 importance indices: {np.argsort(importances)[-10:][::-1]}")
    print(f"  Top-10 importance values: {np.sort(importances)[-10:][::-1]}")
    print(f"  Mean importance: {importances.mean():.2f}")
    print(f"  Median importance: {np.median(importances):.2f}")
    
    # Features with importance > 0
    active_features = (importances > 0).sum()
    print(f"  Active features (importance > 0): {active_features} ({100*active_features/len(importances):.1f}%)")

# ── 5. ERROR ANALYSIS ──
print("\n\n5. DEEP ERROR ANALYSIS")
print("-" * 40)

tta_probs = np.load(ROOT / "experiments/PATCH_FINAL_TTA/results/test_probabilities.npy")
tta_labels = np.load(ROOT / "experiments/PATCH_FINAL_TTA/results/test_labels.npy")
tta_preds = tta_probs.argmax(axis=1)

cm = confusion_matrix(tta_labels, tta_preds)
print("\nConfusion Matrix:")
print(cm)

print("\nDetailed error analysis:")
for true_class in range(5):
    mask_true = tta_labels == true_class
    n_true = mask_true.sum()
    if n_true == 0:
        continue
    preds_for_class = tta_preds[mask_true]
    correct = (preds_for_class == true_class).sum()
    print(f"\n  Grade {true_class} (n={n_true}, correct={correct}, recall={correct/n_true:.3f}):")
    for pred_class in range(5):
        n_pred = (preds_for_class == pred_class).sum()
        if n_pred > 0 and pred_class != true_class:
            print(f"    -> Misclassified as Grade {pred_class}: {n_pred} ({100*n_pred/n_true:.1f}%)")
    
    # Confidence analysis for correct vs incorrect
    correct_mask = (tta_labels == true_class) & (tta_preds == true_class)
    incorrect_mask = (tta_labels == true_class) & (tta_preds != true_class)
    if correct_mask.sum() > 0:
        print(f"    Correct prediction confidence: mean={tta_probs[correct_mask].max(axis=1).mean():.3f}")
    if incorrect_mask.sum() > 0:
        print(f"    Incorrect prediction confidence: mean={tta_probs[incorrect_mask].max(axis=1).mean():.3f}")

# Ordinal error analysis
print("\n\nOrdinal error analysis:")
errors = tta_preds.astype(int) - tta_labels.astype(int)
for dist in range(-4, 5):
    n = (errors == dist).sum()
    if n > 0:
        pct = 100 * n / len(errors)
        print(f"  Error distance {dist:+d}: {n:>4d} ({pct:5.1f}%)")

# Adjacent vs non-adjacent errors
adjacent_errors = ((np.abs(errors) == 1) & (errors != 0)).sum()
far_errors = (np.abs(errors) > 1).sum()
correct = (errors == 0).sum()
print(f"\n  Correct: {correct} ({100*correct/len(errors):.1f}%)")
print(f"  Adjacent errors (±1): {adjacent_errors} ({100*adjacent_errors/len(errors):.1f}%)")
print(f"  Far errors (>±1): {far_errors} ({100*far_errors/len(errors):.1f}%)")

# ── 6. PROBABILITY CALIBRATION ──
print("\n\n6. PROBABILITY CALIBRATION ANALYSIS")
print("-" * 40)

for grade in range(5):
    mask = tta_labels == grade
    if mask.sum() == 0:
        continue
    mean_prob = tta_probs[mask, grade].mean()
    print(f"  Grade {grade}: mean predicted prob = {mean_prob:.3f}, actual freq = {mask.mean():.3f}")

# Overall confidence
max_probs = tta_probs.max(axis=1)
correct_mask = tta_preds == tta_labels
print(f"\n  Overall mean confidence: {max_probs.mean():.3f}")
print(f"  Correct predictions confidence: {max_probs[correct_mask].mean():.3f}")
print(f"  Incorrect predictions confidence: {max_probs[~correct_mask].mean():.3f}")

# Entropy analysis
eps = 1e-10
entropy = -np.sum(tta_probs * np.log(tta_probs + eps), axis=1)
print(f"\n  Mean entropy (all): {entropy.mean():.3f}")
print(f"  Mean entropy (correct): {entropy[correct_mask].mean():.3f}")
print(f"  Mean entropy (incorrect): {entropy[~correct_mask].mean():.3f}")

print("\n\n" + "=" * 80)
print("FORENSIC AUDIT COMPLETE")
print("=" * 80)
