"""EXP07 loading, training, evaluation, and persistence."""
from __future__ import annotations
import json, logging, os, platform, subprocess, time
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, cohen_kappa_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)
from src.meta_learning.artifacts import EXP07Artifacts
from src.meta_learning.config import EXP07Config
from src.training.reporting import write_json
from src.training.runtime import configure_reproducibility, get_runtime_metadata, get_tensorflow

LOGGER = logging.getLogger(__name__)


def load_and_validate(config: EXP07Config) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    data = {}
    for split in ("train", "validation", "test"):
        features = np.load(config.inputs[f"{split}_features"], mmap_mode="r", allow_pickle=False)
        labels = np.load(config.inputs[f"{split}_labels"], mmap_mode="r", allow_pickle=False)
        if features.ndim != 2 or features.shape[1] != config.model["input_dim"] or not np.isfinite(features).all():
            raise ValueError(f"{split} features must be finite with dimension 3072")
        if labels.ndim != 1 or len(labels) != len(features) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"{split} labels are not aligned with features")
        data[split] = (np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int32))
    return data


class NumericalStabilityCallback:
    """Stop training immediately if logs, gradients, or weights become non-finite."""
    def __init__(self, tf: Any) -> None:
        self.tf, self.model = tf, None
    def callback(self) -> Any:
        tf = self.tf
        parent = self
        class _Callback(tf.keras.callbacks.Callback):
            def on_train_batch_end(self, batch: int, logs: dict[str, float] | None = None) -> None:
                if logs and any(not np.isfinite(float(value)) for value in logs.values() if value is not None):
                    self.model.stop_training = True
                    raise FloatingPointError("Non-finite training loss or metric detected")
                if any(not np.isfinite(weight.numpy()).all() for weight in self.model.trainable_weights):
                    self.model.stop_training = True
                    raise FloatingPointError("Non-finite model weight detected")
        return _Callback()


def _metrics(labels: np.ndarray, probabilities: np.ndarray, classes: int) -> dict[str, Any]:
    predicted = probabilities.argmax(axis=1)
    macro = precision_recall_fscore_support(labels, predicted, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(labels, predicted, average="weighted", zero_division=0)
    result: dict[str, Any] = {"accuracy": float(accuracy_score(labels, predicted)), "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)), "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]), "weighted_precision": float(weighted[0]), "weighted_recall": float(weighted[1]), "weighted_f1": float(weighted[2]), "cohen_kappa": float(cohen_kappa_score(labels, predicted)), "matthews_corrcoef": float(matthews_corrcoef(labels, predicted)), "confusion_matrix": confusion_matrix(labels, predicted, labels=list(range(classes))).tolist()}
    try:
        result["roc_auc_ovr_weighted"] = float(roc_auc_score(labels, probabilities, multi_class="ovr", average="weighted", labels=list(range(classes))))
    except ValueError:
        LOGGER.warning("Skipping ROC-AUC: one or more classes are absent in this split.")
    return result


def evaluate(model: Any, features: np.ndarray, labels: np.ndarray, batch_size: int, classes: int) -> tuple[dict[str, Any], np.ndarray]:
    started = time.perf_counter()
    probabilities = np.asarray(model.predict(features, batch_size=batch_size, verbose=0), dtype=np.float32)
    elapsed = time.perf_counter() - started
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("Non-finite predictions generated")
    metrics = _metrics(labels, probabilities, classes)
    metrics["inference_time_seconds"] = elapsed
    return metrics, probabilities


def save_outputs(config: EXP07Config, artifacts: EXP07Artifacts, data: dict[str, tuple[np.ndarray, np.ndarray]], model: Any, history: dict[str, list[float]], validation: tuple[dict[str, Any], np.ndarray], test: tuple[dict[str, Any], np.ndarray], elapsed: float) -> None:
    write_json(history, artifacts.metrics / "history.json")
    validation_metrics, validation_prob = validation; test_metrics, test_prob = test
    write_json(validation_metrics, artifacts.metrics / "validation_metrics.json")
    write_json({"validation": validation_metrics, "test": test_metrics}, artifacts.metrics / "metrics.json")
    for split, metrics, probabilities in (("validation", validation_metrics, validation_prob), ("test", test_metrics, test_prob)):
        labels = data[split][1]; predicted = probabilities.argmax(axis=1)
        np.savetxt(artifacts.predictions / f"{split}_predictions.csv", np.column_stack((np.arange(len(labels)), labels, predicted, probabilities.max(axis=1))), delimiter=",", header="sample_id,true_label,predicted_label,predicted_probability", comments="")
    report = classification_report(data["test"][1], test_prob.argmax(axis=1), labels=list(range(config.model["num_classes"])), output_dict=True, zero_division=0)
    import pandas as pd
    pd.DataFrame(report).transpose().to_csv(artifacts.metrics / "classification_report.csv")
    pd.DataFrame(test_metrics["confusion_matrix"]).to_csv(artifacts.metrics / "confusion_matrix.csv", header=False, index=False)
    summary = {"training_time_seconds": elapsed, "best_epoch": int(np.argmax(history.get("val_accuracy", [0])) + 1), "validation": validation_metrics, "test": test_metrics}
    write_json(summary, artifacts.reports / "experiment_summary.json")
    write_json(config.resolved_dict(), artifacts.reports / "training_configuration.json")
    write_json({"architecture": "tokenized Transformer encoder", "input_dimension": config.model["input_dim"], "token_count": config.model["token_count"], "embedding_dimension": config.model["embedding_dim"], "encoder_blocks": config.model["encoder_blocks"], "attention_heads": config.model["attention_heads"], "feed_forward_dimension": config.model["feed_forward_dim"], "dropout_rate": config.model["dropout_rate"]}, artifacts.reports / "transformer_metadata.json")
    write_json({**get_runtime_metadata(), "numpy_version": np.__version__, "operating_system": platform.platform(), "random_seed": config.seed, "cuda_available": bool(get_tensorflow().config.list_physical_devices("GPU")), "git_commit": _git("rev-parse", "HEAD"), "git_branch": _git("branch", "--show-current")}, artifacts.reports / "environment.json")
    write_json({"training_time_seconds": elapsed, "average_epoch_time_seconds": elapsed / max(1, len(history.get("loss", []))), "validation_inference_seconds": validation_metrics["inference_time_seconds"], "test_inference_seconds": test_metrics["inference_time_seconds"], "peak_ram_usage": _peak_ram()}, artifacts.reports / "performance_statistics.json")
    misclassified = []
    for split, probabilities in (("validation", validation_prob), ("test", test_prob)):
        labels = data[split][1]; predicted = probabilities.argmax(axis=1)
        for index in np.flatnonzero(labels != predicted):
            misclassified.append({"sample_id": int(index), "true_label": int(labels[index]), "predicted_label": int(predicted[index]), "predicted_probability": float(probabilities[index, predicted[index]]), "split": split})
    pd.DataFrame(misclassified).to_csv(artifacts.reports / "misclassified_samples.csv", index=False)
    pd.DataFrame(report).transpose().to_csv(artifacts.reports / "per_class_metrics.csv")


def _git(*args: str) -> str:
    try: return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip() or "unavailable"
    except (OSError, subprocess.CalledProcessError): return "unavailable"

def _peak_ram() -> int | str:
    try:
        import resource; return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (ImportError, AttributeError): return "unavailable"
