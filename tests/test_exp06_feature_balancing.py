"""Focused EXP06 SMOTEENN validation tests."""
from __future__ import annotations

import unittest

import numpy as np

from src.feature_balancing.pipeline import adaptive_k_neighbors, balance_training_features


class EXP06FeatureBalancingTests(unittest.TestCase):
    def test_singleton_class_uses_safe_dynamic_neighbors(self) -> None:
        neighbors, bootstrap = adaptive_k_neighbors(np.array([0, 0, 1], dtype=np.int32))
        self.assertEqual(neighbors, 1)
        self.assertEqual(bootstrap, {1: 2})

    def test_balancing_preserves_float32_dimension_and_alignment(self) -> None:
        features = np.arange(36, dtype=np.float32).reshape(12, 3)
        labels = np.array([0] * 8 + [1] * 4, dtype=np.int32)
        result = balance_training_features(features, labels, seed=42)
        self.assertEqual(result.features.dtype, np.float32)
        self.assertEqual(result.features.shape[1], 3)
        self.assertEqual(len(result.features), len(result.labels))
        self.assertTrue(np.isfinite(result.features).all())
