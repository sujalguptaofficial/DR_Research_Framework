"""TensorFlow runtime configuration and reproducibility metadata."""

from __future__ import annotations

import importlib
import logging
import os
import platform
import random
from typing import Any

import numpy as np

from src.training.config import ReproducibilityConfig
from src.training.tf_dataset import TensorFlowDependencyError


LOGGER = logging.getLogger(__name__)


def get_tensorflow() -> Any:
    """Import TensorFlow only when the training runtime is requested."""

    try:
        return importlib.import_module("tensorflow")
    except ImportError as error:
        raise TensorFlowDependencyError(
            "TensorFlow is not installed. Create a Python 3.10-3.13 environment "
            "and install requirements.txt before running EXP04 Milestone 3."
        ) from error


def configure_reproducibility(seed: int, config: ReproducibilityConfig) -> None:
    """Seed Python, NumPy, and TensorFlow and enable deterministic operations.

    Determinism can reduce throughput and some GPU operations may not have a
    deterministic implementation.  Raising an error in such a case is safer
    for a research baseline than silently producing non-repeatable results.
    """

    tensorflow = get_tensorflow()
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tensorflow.keras.utils.set_random_seed(seed)

    if config.enable_op_determinism:
        tensorflow.config.experimental.enable_op_determinism()
        LOGGER.info("TensorFlow deterministic operations enabled with seed=%d.", seed)
    else:
        LOGGER.warning("TensorFlow deterministic operations are disabled by configuration.")

    policy_name = "mixed_float16" if config.mixed_precision else "float32"
    tensorflow.keras.mixed_precision.set_global_policy(policy_name)
    LOGGER.info("TensorFlow mixed-precision policy: %s", policy_name)


def get_runtime_metadata() -> dict[str, object]:
    """Collect reproducibility details that explain where training was executed."""

    tensorflow = get_tensorflow()
    gpu_devices = tensorflow.config.list_physical_devices("GPU")
    gpu_names = [device.name for device in gpu_devices]
    return {
        "tensorflow_version": tensorflow.__version__,
        "python_version": platform.python_version(),
        "cpu_name": platform.processor() or platform.machine(),
        "gpu_name": ", ".join(gpu_names) if gpu_names else "None",
        "training_device": "GPU" if gpu_names else "CPU",
        "mixed_precision_status": tensorflow.keras.mixed_precision.global_policy().name,
    }


__all__ = ["configure_reproducibility", "get_runtime_metadata", "get_tensorflow"]
