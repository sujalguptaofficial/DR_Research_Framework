"""Fast regression tests for EXP04 Milestone 2 data contracts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.config import load_exp04_config
from src.training.artifacts import ExperimentArtifacts
from src.training.project_structure import validate_exp04_dataset
from src.training.tf_dataset import load_normalized_array
from src.models.densenet121 import build_densenet121_backbone


class EXP04DatasetLoaderTests(unittest.TestCase):
    """Verify configuration, split isolation, and the normalized-array contract."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_exp04_config(
            PROJECT_ROOT / "configs" / "exp04_training.yaml",
            PROJECT_ROOT,
        )

    def test_split_manifests_are_complete_and_disjoint(self) -> None:
        """CSV IDs must map one-to-one to EXP03 arrays with no split leakage."""

        fast_config = replace(
            self.config,
            data=replace(self.config.data, validate_array_contents=False),
        )
        report = validate_exp04_dataset(fast_config)

        self.assertEqual(report.splits["train"].record_count, 2930)
        self.assertEqual(report.splits["valid"].record_count, 366)
        self.assertEqual(report.splits["test"].record_count, 366)
        self.assertEqual(report.cross_split_overlaps, {
            "train_valid": 0,
            "train_test": 0,
            "valid_test": 0,
        })

    def test_normalized_array_has_the_declared_tensor_contract(self) -> None:
        """A future CNN always receives float32 RGB arrays of the configured size."""

        array_path = (
            self.config.data.paths.train_normalized / "cad5b1a82e60.npy"
        )
        image = load_normalized_array(
            str(array_path).encode("utf-8"),
            self.config.data.image_shape,
            self.config.data.image_dtype,
        )

        self.assertEqual(image.shape, self.config.data.image_shape)
        self.assertEqual(image.dtype, np.float32)
        self.assertTrue(np.isfinite(image).all())

    def test_milestone_four_training_configuration_and_artifacts(self) -> None:
        """DenseNet121 must retain the shared Milestone 2 data contract."""

        artifacts = ExperimentArtifacts.from_config(self.config)

        self.assertEqual(self.config.milestone, 4)
        self.assertEqual(self.config.model.architecture, "densenet121")
        self.assertEqual(self.config.model.weights, "imagenet")
        self.assertEqual(self.config.training.warmup.epochs, 5)
        self.assertEqual(self.config.training.fine_tuning.unfreeze_layers, 10)
        self.assertEqual(artifacts.checkpoint_path.name, "best_densenet121.keras")
        self.assertEqual(artifacts.feature_extractor_path.name, "feature_extractor.keras")
        self.assertEqual(artifacts.root.name, "densenet121")
        self.assertEqual(artifacts.tensorboard_dir.name, "tensorboard")
        self.assertEqual(artifacts.cache_dir.name, "cache")
        self.assertEqual(artifacts.dataset_validation_path.parent.name, "reports")

        resnet_config = replace(
            self.config,
            model=replace(self.config.model, architecture="resnet50"),
        )
        resnet_artifacts = ExperimentArtifacts.from_config(resnet_config)
        self.assertEqual(resnet_artifacts.checkpoint_path.name, "best_resnet50.keras")
        self.assertEqual(resnet_artifacts.root.name, "resnet50")
        self.assertEqual(resnet_artifacts.tensorboard_dir.name, "tensorboard")
        self.assertNotEqual(artifacts.root, resnet_artifacts.root)
        self.assertNotEqual(artifacts.feature_extractor_path, resnet_artifacts.feature_extractor_path)
        self.assertNotEqual(artifacts.cache_dir, resnet_artifacts.cache_dir)
        self.assertEqual(
            artifacts.feature_extractor_path,
            self.config.data.paths.output_dir / "densenet121" / "models" / "feature_extractor.keras",
        )
        self.assertEqual(
            resnet_artifacts.feature_extractor_path,
            self.config.data.paths.output_dir / "resnet50" / "models" / "feature_extractor.keras",
        )

    def test_densenet121_builder_uses_the_shared_model_contract(self) -> None:
        """The model factory receives the requested top-less ImageNet backbone."""

        captured: dict[str, object] = {}

        class Applications:
            @staticmethod
            def DenseNet121(**kwargs: object) -> dict[str, object]:
                captured.update(kwargs)
                return kwargs

        class Keras:
            applications = Applications()

        class TensorFlow:
            keras = Keras()

        backbone = build_densenet121_backbone(
            self.config.data.image_shape,
            self.config.model.weights,
            TensorFlow(),
        )

        self.assertFalse(captured["include_top"])
        self.assertEqual(captured["weights"], "imagenet")
        self.assertEqual(captured["input_shape"], (224, 224, 3))
        self.assertEqual(backbone, captured)


if __name__ == "__main__":
    unittest.main()
