"""Step 02: Train the production cost-sensitive LightGBM meta-learner on SMOTEENN features.

Pipeline:
  1. Load clean 3,072-D L2-normalized dual-CNN features from outputs/final_clean/EXP05.
  2. Apply SMOTE (k=5, not majority) followed by EditedNearestNeighbours (k=3, kind_sel='all')
     strictly to the clean training partition (N=2,804 -> 7,135 -> 6,678).
  3. Compute inverse-frequency balanced class weights on the post-SMOTEENN distribution.
  4. Fit deterministic LightGBM with sample_weight and persist model plus exact class counts.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import EditedNearestNeighbours
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parent.parent
CLEAN_EXP05 = ROOT / "outputs" / "final_clean" / "EXP05"
FINAL_OUT = ROOT / "outputs" / "final_model"

SEED = 42
NUM_CLASSES = 5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOGGER = logging.getLogger("train_final_model")


def run_smoteenn_with_counts(
    features: np.ndarray,
    labels: np.ndarray,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, int]]]:
    """Apply SMOTE followed by ENN and record exact stage-by-stage class counts."""
    labels = np.asarray(labels, dtype=np.int32)
    counts_before = Counter(labels.tolist())
    singleton = {label: 2 for label, count in counts_before.items() if count == 1}
    smallest = min(max(count, 2) for count in counts_before.values())
    k_neighbors = max(1, min(5, smallest - 1))

    src_f, src_l = features, labels
    if singleton:
        src_f, src_l = RandomOverSampler(
            sampling_strategy=singleton,
            random_state=seed,
        ).fit_resample(src_f, src_l)

    sm_f, sm_l = SMOTE(
        sampling_strategy="not majority",
        k_neighbors=k_neighbors,
        random_state=seed,
    ).fit_resample(src_f, src_l)

    bal_f, bal_l = EditedNearestNeighbours(
        n_neighbors=3,
        kind_sel="all",
    ).fit_resample(sm_f, sm_l)

    stage_counts = {
        "before_smoteenn": {str(k): int(v) for k, v in sorted(counts_before.items())},
        "after_smote": {str(k): int(v) for k, v in sorted(Counter(sm_l.tolist()).items())},
        "after_enn": {str(k): int(v) for k, v in sorted(Counter(bal_l.tolist()).items())},
    }
    return bal_f.astype(np.float32), bal_l.astype(np.int32), stage_counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the cost-sensitive LightGBM meta-learner on training-only SMOTEENN embeddings."
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=CLEAN_EXP05,
        help="Directory containing clean 3,072-D L2-normalized EXP05 embeddings and labels.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=FINAL_OUT,
        help="Output directory for trained LightGBM model and SMOTEENN count manifest.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Deterministic random seed for SMOTEENN and LightGBM.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    features_dir = args.features_dir
    out_dir = args.output_dir
    seed = int(args.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Loading clean training features from %s", features_dir)
    tx = np.load(features_dir / "features/fused/train_features_l2.npy").astype(np.float32)
    ty = np.load(features_dir / "labels/train_labels.npy").astype(np.int32)
    LOGGER.info("Loaded %d training samples with feature dimension %d", len(ty), tx.shape[1])

    bal_f, bal_l, stage_counts = run_smoteenn_with_counts(tx, ty, seed=seed)
    LOGGER.info("After SMOTEENN: %d -> %d samples", len(ty), len(bal_l))
    LOGGER.info("Post-ENN distribution: %s", stage_counts["after_enn"])

    cw_balanced = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=bal_l)
    sample_weights = np.asarray([cw_balanced[label] for label in bal_l], dtype=np.float64)

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=NUM_CLASSES,
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )
    model.fit(bal_f, bal_l, sample_weight=sample_weights)

    model_dir = out_dir / "model"
    results_dir = out_dir / "results"
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "lightgbm_cost_sensitive.pkl"
    joblib.dump(model, model_path)
    (results_dir / "smoteenn_counts.json").write_text(
        json.dumps(
            {
                "initial_total": int(len(ty)),
                "post_smote_total": int(sum(stage_counts["after_smote"].values())),
                "post_enn_total": int(len(bal_l)),
                "counts": stage_counts,
                "balanced_class_weights": {
                    str(i): float(w) for i, w in enumerate(cw_balanced)
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Saved trained model to %s", model_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
