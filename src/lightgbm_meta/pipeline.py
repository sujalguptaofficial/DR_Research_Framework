"""Deterministic LightGBM training, evaluation, and persistence."""
from __future__ import annotations
import json, logging, platform, subprocess, time
from pathlib import Path
from typing import Any
import joblib
import lightgbm as lgb
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, cohen_kappa_score, confusion_matrix, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score
from src.lightgbm_meta.artifacts import EXP08Artifacts
from src.lightgbm_meta.config import EXP08Config
from src.training.reporting import write_json

LOGGER = logging.getLogger(__name__)


def load_inputs(config: EXP08Config) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    arrays = {}
    for name, path in config.inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required input artifact is missing: {path}")
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    train_x, train_y = np.asarray(arrays["train_features"], dtype=np.float32), np.asarray(arrays["train_labels"], dtype=np.int32)
    valid_x, valid_y = np.asarray(arrays["validation_features"], dtype=np.float32), np.asarray(arrays["validation_labels"], dtype=np.int32)
    if train_x.ndim != 2 or valid_x.ndim != 2 or train_x.shape[1] != valid_x.shape[1] or not np.isfinite(train_x).all() or not np.isfinite(valid_x).all():
        raise ValueError("EXP08 features must be finite two-dimensional matrices with matching dimensions")
    if train_x.shape[0] != len(train_y) or valid_x.shape[0] != len(valid_y):
        raise ValueError("EXP08 feature and label row counts do not match")
    if np.any(train_y < 0) or np.any(train_y >= config.model["num_classes"]) or np.any(valid_y < 0) or np.any(valid_y >= config.model["num_classes"]):
        raise ValueError("EXP08 labels fall outside the configured class range")
    return train_x, train_y, valid_x, valid_y


def build_model(config: EXP08Config) -> lgb.LGBMClassifier:
    params = config.model.copy(); params.pop("objective", None); params.pop("num_classes", None)
    return lgb.LGBMClassifier(objective="multiclass", num_class=config.model["num_classes"], random_state=config.seed, deterministic=True, force_col_wise=True, **params)


def train_model(model: lgb.LGBMClassifier, train_x: np.ndarray, train_y: np.ndarray) -> tuple[lgb.LGBMClassifier, dict[str, Any], float]:
    started = time.perf_counter()
    # Deliberately no eval_set, callbacks, or early_stopping_rounds: all configured rounds run.
    model.fit(train_x, train_y)
    elapsed = time.perf_counter() - started
    history = {"n_estimators": int(model.n_estimators), "objective": "multiclass", "training_time_seconds": float(elapsed), "early_stopping": False}
    return model, history, elapsed


def evaluate(model: lgb.LGBMClassifier, features: np.ndarray, labels: np.ndarray, classes: int) -> tuple[dict[str, Any], np.ndarray]:
    probabilities = np.asarray(model.predict_proba(features), dtype=np.float64)
    if probabilities.shape != (len(labels), classes) or not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("LightGBM prediction probabilities failed shape, finiteness, or normalization validation")
    predicted = probabilities.argmax(axis=1)
    macro = precision_recall_fscore_support(labels, predicted, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(labels, predicted, average="weighted", zero_division=0)
    metrics: dict[str, Any] = {"accuracy": float(accuracy_score(labels, predicted)), "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)), "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]), "weighted_f1": float(weighted[2]), "cohen_kappa": float(cohen_kappa_score(labels, predicted)), "matthews_corrcoef": float(matthews_corrcoef(labels, predicted)), "confusion_matrix": confusion_matrix(labels, predicted, labels=list(range(classes))).tolist()}
    try:
        metrics["roc_auc_ovr_weighted"] = float(roc_auc_score(labels, probabilities, multi_class="ovr", average="weighted", labels=list(range(classes))))
    except ValueError:
        LOGGER.warning("ROC-AUC unavailable because an evaluation class is absent")
    return metrics, probabilities


def save_outputs(config: EXP08Config, artifacts: EXP08Artifacts, model: lgb.LGBMClassifier, history: dict[str, Any], metrics: dict[str, Any], labels: np.ndarray, probabilities: np.ndarray) -> None:
    joblib.dump(model, artifacts.model)
    write_json({"training": history, "evaluation": metrics}, artifacts.metrics / "history.json")
    write_json(metrics, artifacts.metrics / "metrics.json")
    write_json(config.resolved_dict(), artifacts.reports / "training_configuration.json")
    report = classification_report(labels, probabilities.argmax(axis=1), labels=list(range(config.model["num_classes"])), output_dict=True, zero_division=0)
    import pandas as pd
    pd.DataFrame(report).transpose().to_csv(artifacts.metrics / "classification_report.csv")
    pd.DataFrame(metrics["confusion_matrix"]).to_csv(artifacts.metrics / "confusion_matrix.csv", header=False, index=False)
    write_json({"python_version": platform.python_version(), "numpy_version": np.__version__, "lightgbm_version": lgb.__version__, "operating_system": platform.platform(), "random_seed": config.seed, "git_commit": _git("rev-parse", "HEAD"), "git_branch": _git("branch", "--show-current")}, artifacts.reports / "environment.json")
    pd.DataFrame(report).transpose().to_csv(artifacts.reports / "per_class_metrics.csv")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip() or "unavailable"
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
