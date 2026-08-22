"""
Train the final production model: Cost-Sensitive LightGBM on SMOTEENN-balanced features.

Methodology:
  1. Load clean features from outputs/final_clean/EXP05
  2. Apply SMOTEENN to training data (not test/validation)
  3. Compute balanced class weights on the SMOTEENN'd distribution
  4. Train LightGBM with sample_weight= (not class_weight parameter)
  5. Save trained model for inference

This exactly reproduces the winning "balanced_weights" strategy from
experiments/FINAL_OPTIMIZATION_EXPERIMENTS/exp03_cost_sensitive.py
"""
import json
import logging
import os
from pathlib import Path
from collections import Counter

import joblib
import numpy as np
import lightgbm as lgb
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import EditedNearestNeighbours
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parent.parent
CLEAN_EXP05 = ROOT / "outputs" / "final_clean" / "EXP05"
FINAL_OUT = ROOT / "outputs" / "final_model"
FINAL_OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_CLASSES = 5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOGGER = logging.getLogger("train_final_model")


def run_smoteenn(features, labels, seed=SEED):
    """Apply SMOTEENN exactly as in the validated experiment scripts."""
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


def main():
    LOGGER.info("Loading clean training features from %s", CLEAN_EXP05)
    tx = np.load(CLEAN_EXP05 / "features/fused/train_features_l2.npy").astype(np.float32)
    ty = np.load(CLEAN_EXP05 / "labels/train_labels.npy").astype(np.int32)
    LOGGER.info("Loaded %d training samples, feature dim=%d", len(ty), tx.shape[1])

    # Step 1: SMOTEENN
    bal_f, bal_l = run_smoteenn(tx, ty)
    LOGGER.info("After SMOTEENN: %d -> %d samples", len(ty), len(bal_l))
    LOGGER.info("Class distribution: %s", dict(sorted(Counter(bal_l.tolist()).items())))

    # Step 2: Compute balanced class weights on SMOTEENN'd distribution
    cw_balanced = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=bal_l)
    sample_weights = np.array([cw_balanced[l] for l in bal_l])
    LOGGER.info("Balanced class weights: %s", {i: f"{w:.4f}" for i, w in enumerate(cw_balanced)})

    # Step 3: Train LightGBM with sample weights
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=NUM_CLASSES,
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        random_state=SEED,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )
    model.fit(bal_f, bal_l, sample_weight=sample_weights)

    # Step 4: Save
    model_dir = FINAL_OUT / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "lightgbm_cost_sensitive.pkl"
    joblib.dump(model, model_path)
    LOGGER.info("Saved final model to %s", model_path)


if __name__ == "__main__":
    main()
