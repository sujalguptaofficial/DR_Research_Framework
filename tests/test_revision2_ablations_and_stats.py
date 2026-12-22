"""Unit and integration tests for EXP12 metrics, SMOTEENN counts, geometry, and bootstrap tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.exp12.ablation_stats import (
    analyze_hypersphere_geometry,
    bootstrap_confidence_intervals,
    compute_ece_and_brier,
    compute_fold_smoteenn_counts,
    g_mean_score,
    paired_bootstrap_difference,
    run_smoteenn_with_stage_counts,
)


class Revision2AblationsAndStatsTests(unittest.TestCase):
    """Test G-Mean, calibration, hypersphere shrinkage, SMOTEENN counts, and paired bootstrap."""

    def test_g_mean_detects_single_class_collapse(self) -> None:
        y_true = np.array([0, 0, 1, 2, 3, 4], dtype=np.int32)
        y_Collapsed = np.array([4, 4, 4, 4, 4, 4], dtype=np.int32)
        self.assertEqual(g_mean_score(y_true, y_Collapsed), 0.0)
        self.assertAlmostEqual(g_mean_score(y_true, y_true), 1.0, places=7)

    def test_ece_and_brier_boundary_conditions(self) -> None:
        y_true = np.array([0, 1, 2, 3, 4], dtype=np.int32)
        perfect = np.eye(5, dtype=np.float64)
        ece, brier = compute_ece_and_brier(y_true, perfect)
        self.assertAlmostEqual(ece, 0.0, places=12)
        self.assertAlmostEqual(brier, 0.0, places=12)

        wrong = np.roll(perfect, shift=1, axis=1)
        ece_w, brier_w = compute_ece_and_brier(y_true, wrong)
        self.assertAlmostEqual(ece_w, 1.0, places=12)
        self.assertAlmostEqual(brier_w, 2.0, places=12)

    def test_hypersphere_geometry_detects_chordal_shrinkage(self) -> None:
        rng = np.random.RandomState(42)
        raw = rng.randn(80, 16).astype(np.float32)
        raw /= np.linalg.norm(raw, axis=1, keepdims=True)
        labels = np.array([0] * 40 + [1] * 10 + [2] * 10 + [3] * 10 + [4] * 10, dtype=np.int32)
        bal, _, counts = run_smoteenn_with_stage_counts(raw, labels, seed=42)
        geom = analyze_hypersphere_geometry(raw, bal)
        self.assertAlmostEqual(geom["raw_l2_norm_mean"], 1.0, places=5)
        self.assertLess(geom["balanced_l2_norm_min"], 0.99)
        self.assertGreater(geom["fraction_norm_below_0.99"], 0.0)
        self.assertEqual(counts["after_smote_total"], 200)

    def test_paired_bootstrap_identities_and_antisymmetry(self) -> None:
        rng = np.random.RandomState(7)
        y_true = np.repeat(np.arange(5, dtype=np.int32), 20)
        probs_a = np.eye(5, dtype=np.float64)[y_true] * 0.80 + 0.04
        noisy_preds = y_true.copy()
        noisy_preds[::3] = (noisy_preds[::3] + 1) % 5
        probs_b = np.eye(5, dtype=np.float64)[noisy_preds] * 0.80 + 0.04

        null_res = paired_bootstrap_difference(y_true, probs_a, probs_a, n_boot=500, seed=42)
        self.assertEqual(null_res["accuracy"]["delta"], 0.0)
        self.assertEqual(null_res["accuracy"]["p_two_sided"], 1.0)

        ab = paired_bootstrap_difference(y_true, probs_a, probs_b, n_boot=1000, seed=42)
        ba = paired_bootstrap_difference(y_true, probs_b, probs_a, n_boot=1000, seed=42)
        self.assertAlmostEqual(ab["accuracy"]["delta"], -ba["accuracy"]["delta"], places=12)
        self.assertGreater(ab["macro_f1"]["ci95"][0], 0.0)
        self.assertLess(ab["macro_f1"]["p_two_sided"], 0.01)

        cis = bootstrap_confidence_intervals(y_true, probs_b, n_boot=400, seed=42)
        self.assertLess(cis["accuracy"][0], cis["accuracy"][1])

    def test_exact_clean_aptos_smoteenn_counts_when_features_present(self) -> None:
        feat_path = PROJECT_ROOT / "outputs/final_clean/EXP05/features/fused/train_features_l2.npy"
        lbl_path = PROJECT_ROOT / "outputs/final_clean/EXP05/labels/train_labels.npy"
        if not (feat_path.is_file() and lbl_path.is_file()):
            self.skipTest("Clean EXP05 features are not present in this checkout.")

        tx = np.load(feat_path).astype(np.float32)
        ty = np.load(lbl_path).astype(np.int32)
        _, _, full_diag = run_smoteenn_with_stage_counts(tx, ty, seed=42)
        self.assertEqual(full_diag["before_total"], 2804)
        self.assertEqual(full_diag["after_smote_total"], 7135)
        self.assertEqual(full_diag["after_enn_total"], 6678)
        self.assertEqual(
            full_diag["after_enn_per_class"],
            {"0": 1427, "1": 1408, "2": 1037, "3": 1399, "4": 1407},
        )

        fold_diags = compute_fold_smoteenn_counts(tx, ty, n_splits=3, seed=42)
        self.assertEqual([d["after_enn_total"] for d in fold_diags], [4451, 4426, 4425])


if __name__ == "__main__":
    unittest.main()
