"""Regression tests for EXP07 Transformer tokenization and post-SMOTEENN shuffling."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if (PROJECT_ROOT / ".keras_config").is_dir():
    os.environ["KERAS_HOME"] = str(PROJECT_ROOT / ".keras_config")

from experiments.EXP07.run import build_training_dataset
from src.meta_learning.model import build_transformer
from src.training.runtime import get_tensorflow


class TransformerShufflingAndTokenizationTests(unittest.TestCase):
    """Verify parameter counts for both tokenizers and class mixing under dataset shuffle."""

    def _cfg(self, tokenization: str) -> SimpleNamespace:
        return SimpleNamespace(
            model={
                "input_dim": 3072,
                "num_classes": 5,
                "token_count": 24,
                "embedding_dim": 128,
                "tokenization": tokenization,
                "encoder_blocks": 2,
                "attention_heads": 4,
                "feed_forward_dim": 256,
                "dropout_rate": 0.2,
            }
        )

    def test_global_linear_and_contiguous_chunk_tokenizers_have_expected_shapes(self) -> None:
        m_global = build_transformer(self._cfg("global_linear"))
        self.assertEqual(m_global.count_params(), 9705861)

        m_chunks = build_transformer(self._cfg("contiguous_chunks"))
        self.assertEqual(m_chunks.count_params(), 282117)

        with self.assertRaises(ValueError):
            build_transformer(self._cfg("invalid_mode"))

    def test_post_smoteenn_shuffling_eliminates_monotonically_sorted_tail_batches(self) -> None:
        tf = get_tensorflow()
        features = np.zeros((320, 16), dtype=np.float32)
        sorted_labels = np.repeat(np.arange(5, dtype=np.int32), 64)

        ds_unshuffled = build_training_dataset(
            tf, features, sorted_labels, batch_size=64, shuffle=False, seed=42
        )
        tail_unshuffled = [batch_y.numpy() for _, batch_y in ds_unshuffled][-1]
        self.assertEqual(set(tail_unshuffled.tolist()), {4})

        ds_shuffled = build_training_dataset(
            tf, features, sorted_labels, batch_size=64, shuffle=True, seed=42
        )
        tail_shuffled = [batch_y.numpy() for _, batch_y in ds_shuffled][-1]
        self.assertGreaterEqual(len(set(tail_shuffled.tolist())), 4)


if __name__ == "__main__":
    unittest.main()
