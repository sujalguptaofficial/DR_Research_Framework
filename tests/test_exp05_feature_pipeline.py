"""Regression tests for EXP05's streaming feature artifact contract."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extraction.artifacts import EXP05Artifacts
from src.feature_extraction.config import load_exp05_config
from src.feature_extraction.pipeline import (
    _matrix_validation,
    _stream_model_features,
    _write_fused_features,
)


class FakeModel:
    """Small deterministic model double that avoids TensorFlow in unit tests."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension

    def __call__(self, images: np.ndarray, training: bool = False) -> np.ndarray:
        del training
        return np.full((len(images), self.dimension), 1.0, dtype=np.float32)


class EXP05FeaturePipelineTests(unittest.TestCase):
    """Validate matrix dimensions, normalization, and isolated output paths."""

    def test_streamed_backbone_and_fused_features_have_required_dimensions(self) -> None:
        dataset = [
            (np.zeros((2, 4, 4, 3), dtype=np.float32), np.zeros((2, 5), dtype=np.float32)),
            (np.zeros((1, 4, 4, 3), dtype=np.float32), np.zeros((1, 5), dtype=np.float32)),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            resnet_path = root / "resnet.npy"
            densenet_path = root / "densenet.npy"
            raw_path = root / "raw.npy"
            l2_path = root / "l2.npy"
            _stream_model_features(FakeModel(2048), dataset, resnet_path, 3, 2048, "resnet50")
            _stream_model_features(FakeModel(1024), dataset, densenet_path, 3, 1024, "densenet121")
            _write_fused_features(resnet_path, densenet_path, raw_path, l2_path, 3)
            self.assertEqual(_matrix_validation(raw_path, (3, 3072))["shape"], [3, 3072])
            validation = _matrix_validation(l2_path, (3, 3072))
            self.assertLess(validation["max_l2_norm_deviation"], 1e-6)

    def test_configuration_preserves_exp04_as_read_only_input(self) -> None:
        config = load_exp05_config(
            PROJECT_ROOT / "configs" / "exp05_feature_extraction.yaml",
            PROJECT_ROOT,
        )
        artifacts = EXP05Artifacts.from_config(config)
        self.assertEqual(artifacts.root, PROJECT_ROOT / "outputs" / "EXP05")
        self.assertEqual(config.resnet50_model_path.parent.name, "models")
        self.assertNotIn("EXP04", str(artifacts.root))


if __name__ == "__main__":
    unittest.main()
