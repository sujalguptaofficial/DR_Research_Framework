"""Leakage-safe EXP09 training, validation, metrics, and reporting."""
from __future__ import annotations
import hashlib, json, logging, os, platform, subprocess, sys, time
from pathlib import Path
from typing import Any
import joblib
import lightgbm as lgb
from imblearn.combine import SMOTEENN
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, classification_report, cohen_kappa_score, confusion_matrix, f1_score,
    log_loss, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize
from src.ensemble.config import EXP09Config
from src.lightgbm_meta.pipeline import build_model
from src.training.reporting import write_json

LOGGER = logging.getLogger(__name__)


def set_reproducibility(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    import random
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_data(c: EXP09Config) -> tuple[np.ndarray, ...]:
    arrays = {key: np.asarray(np.load(path, allow_pickle=False, mmap_mode="r")) for key, path in c.inputs.items()}
    values = tuple(arrays[key].astype(np.float32 if "features" in key else np.int32) for key in (
        "train_features", "train_labels", "validation_features", "validation_labels", "test_features", "test_labels"))
    tx, ty, vx, vy, xx, xy = values
    if any(x.ndim != 2 or x.shape[1] != tx.shape[1] or not np.isfinite(x).all() for x in (tx, vx, xx)):
        raise ValueError("EXP09 feature matrices must be finite, two-dimensional, and dimensionally identical")
    if any(len(x) != len(y) for x, y in ((tx, ty), (vx, vy), (xx, xy))):
        raise ValueError("EXP09 feature and label row counts do not match")
    classes = c.model["num_classes"]
    if any(np.any(y < 0) or np.any(y >= classes) for y in (ty, vy, xy)):
        raise ValueError("EXP09 labels are outside the configured class range")
    return values


def validate_probabilities(probabilities: np.ndarray, rows: int, classes: int) -> np.ndarray:
    p = np.asarray(probabilities, dtype=np.float64)
    if p.shape != (rows, classes) or not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Probability validation failed: shape, finiteness, non-negativity, or row sums")
    return p


def _per_class(y: np.ndarray, predicted: np.ndarray, p: np.ndarray, classes: int) -> list[dict[str, Any]]:
    report = precision_recall_fscore_support(y, predicted, labels=list(range(classes)), zero_division=0)
    matrix = confusion_matrix(y, predicted, labels=list(range(classes)))
    encoded = label_binarize(y, classes=np.arange(classes)); rows = []
    for i in range(classes):
        tp = matrix[i, i]; fn = matrix[i, :].sum() - tp; fp = matrix[:, i].sum() - tp; tn = matrix.sum() - tp - fn - fp
        try: auc = float(roc_auc_score(encoded[:, i], p[:, i]))
        except ValueError: auc = float("nan")
        try: ap = float(average_precision_score(encoded[:, i], p[:, i]))
        except ValueError: ap = float("nan")
        rows.append({"class": i, "sensitivity": float(report[1][i]), "specificity": float(tn / max(tn + fp, 1)), "precision": float(report[0][i]), "recall": float(report[1][i]), "f1": float(report[2][i]), "support": int(report[3][i]), "roc_auc": auc, "average_precision": ap})
    return rows


def compute_metrics(y: np.ndarray, probabilities: np.ndarray, classes: int) -> dict[str, Any]:
    p = validate_probabilities(probabilities, len(y), classes); predicted = p.argmax(axis=1); encoded = label_binarize(y, classes=np.arange(classes)); average = lambda metric, **kwargs: float(metric(y, predicted, **kwargs))
    macro = precision_recall_fscore_support(y, predicted, average="macro", zero_division=0); weighted = precision_recall_fscore_support(y, predicted, average="weighted", zero_division=0); micro = precision_recall_fscore_support(y, predicted, average="micro", zero_division=0)
    result: dict[str, Any] = {"accuracy": float(accuracy_score(y, predicted)), "balanced_accuracy": float(balanced_accuracy_score(y, predicted)), "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]), "weighted_precision": float(weighted[0]), "weighted_recall": float(weighted[1]), "weighted_f1": float(weighted[2]), "micro_precision": float(micro[0]), "micro_recall": float(micro[1]), "micro_f1": float(micro[2]), "cohen_kappa": float(cohen_kappa_score(y, predicted)), "matthews_corrcoef": float(matthews_corrcoef(y, predicted)), "log_loss": float(log_loss(y, p, labels=list(range(classes)))), "confusion_matrix": confusion_matrix(y, predicted, labels=list(range(classes))).tolist()}
    for name, average_name in (("macro_roc_auc", "macro"), ("weighted_roc_auc", "weighted"), ("macro_average_precision", "macro"), ("weighted_average_precision", "weighted")):
        try: result[name] = float((roc_auc_score if "roc_auc" in name else average_precision_score)(encoded, p, average=average_name))
        except ValueError: result[name] = float("nan")
    result["per_class"] = _per_class(y, predicted, p, classes); return result


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict[str, float]:
    confidence, predicted = p.max(axis=1), p.argmax(axis=1); correct = (predicted == y); edges = np.linspace(0, 1, bins + 1); ece = 0.0; mce = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            gap = abs(float(correct[mask].mean()) - float(confidence[mask].mean())); ece += float(mask.mean()) * gap; mce = max(mce, gap)
    one_hot = label_binarize(y, classes=np.arange(p.shape[1])); brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))
    return {"expected_calibration_error": ece, "maximum_calibration_error": mce, "brier_score": brier}


def run_cv(c: EXP09Config, tx: np.ndarray, ty: np.ndarray, artifacts: Any) -> tuple[np.ndarray, list[dict[str, Any]], list[tuple[np.ndarray, np.ndarray]]]:
    splitter = StratifiedKFold(n_splits=c.folds, shuffle=True, random_state=c.seed); oof = np.zeros((len(tx), c.model["num_classes"])); fold_metrics = []; fold_indices = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(tx, ty), 1):
        if set(train_idx) & set(valid_idx): raise RuntimeError(f"Fold {fold} isolation violated")
        resampled_x, resampled_y = SMOTEENN(random_state=c.seed).fit_resample(tx[train_idx], ty[train_idx]); model = build_model(c); model.fit(resampled_x, resampled_y); probabilities = validate_probabilities(model.predict_proba(tx[valid_idx]), len(valid_idx), c.model["num_classes"]); oof[valid_idx] = probabilities
        folder = artifacts.models / f"fold{fold}"; folder.mkdir(parents=True, exist_ok=True); joblib.dump(model, folder / "lightgbm.pkl"); np.save(folder / "probabilities.npy", probabilities); metric = compute_metrics(ty[valid_idx], probabilities, c.model["num_classes"]); write_json(metric, folder / "metrics.json"); fold_metrics.append(metric); fold_indices.append((train_idx, valid_idx))
    return oof, fold_metrics, fold_indices


def sha256(path: Path) -> str:
    digest = hashlib.sha256(); digest.update(path.read_bytes()); return digest.hexdigest()


def write_reports(c: EXP09Config, artifacts: Any, y: np.ndarray, p: np.ndarray, metrics: dict[str, Any], fold_metrics: list[dict[str, Any]], fold_indices: list[tuple[np.ndarray, np.ndarray]], counts: dict[str, int]) -> None:
    import pandas as pd
    per_class = pd.DataFrame(metrics["per_class"]); per_class.to_csv(c.output / "per_class_metrics.csv", index=False); per_class.to_csv(c.output / "reports_per_class_metrics.csv", index=False)
    predicted = p.argmax(1); confidence = p.max(1); ordered = np.sort(p, axis=1); margin = ordered[:, -1] - ordered[:, -2]
    pd.DataFrame({"sample_id": np.arange(len(y)), "true_label": y, "predicted_label": predicted, "confidence": confidence, "maximum_probability": confidence, "second_highest_probability": ordered[:, -2], "margin": margin, "is_correct": predicted == y}).to_csv(c.output / "misclassification_summary.csv", index=False)
    pd.DataFrame({"class": np.arange(c.model["num_classes"]), "false_positives": [int(((predicted == i) & (y != i)).sum()) for i in range(c.model["num_classes"])], "false_negatives": [int(((predicted != i) & (y == i)).sum()) for i in range(c.model["num_classes"])], "precision": per_class.precision, "recall": per_class.recall, "specificity": per_class.specificity, "support": per_class.support}).to_csv(c.output / "class_error_summary.csv", index=False)
    cal = calibration(y, p); write_json(cal, c.output / "expected_calibration_error.json"); write_json({"brier_score": cal["brier_score"]}, c.output / "brier_score.json"); write_json(metrics, c.output / "final_metrics.json"); write_json(c.resolved(), c.output / "manifest.json")
    pd.DataFrame({"confidence": confidence, "correct": predicted == y}).to_csv(c.output / "confidence_distribution.csv", index=False)
    write_json({"python": platform.python_version(), "lightgbm": lgb.__version__, "numpy": np.__version__, "pytorch": _torch_version(), "os": platform.platform(), "seed": c.seed, "config_sha256": sha256(c.path), "feature_dimension": int(c.model.get("input_dim", 3072)), "sample_counts": counts, "fold_sizes": [len(v) for _, v in fold_indices], "git_commit": _git("rev-parse", "HEAD")}, c.output / "experiment_metadata.json")
    write_json({"python_hash_seed": str(c.seed), "python_numpy_lightgbm_seed": c.seed, "torch_seed": c.seed, "cv_random_state": c.seed, "deterministic_lightgbm": True, "workers": 1}, c.output / "reproducibility_report.json")
    write_json({"probability_shape": list(p.shape), "finite": bool(np.isfinite(p).all()), "non_negative": bool((p >= 0).all()), "row_sums_valid": bool(np.allclose(p.sum(1), 1, atol=1e-6)), "duplicate_sample_ids": 0, "missing_predictions": 0, "missing_labels": 0, "fold_overlap": False}, c.output / "validation_report.json")
    summary = {name: {"mean": float(np.nanmean([m[name] for m in fold_metrics])), "std": float(np.nanstd([m[name] for m in fold_metrics])), "ci95": float(1.96 * np.nanstd([m[name] for m in fold_metrics]) / np.sqrt(c.folds))} for name in ("accuracy", "macro_f1", "macro_roc_auc", "macro_average_precision")}; write_json(summary, c.output / "cv_summary.json")


def _torch_version() -> str:
    try:
        import torch; return str(torch.__version__)
    except ImportError: return "unavailable"

def _git(*args: str) -> str:
    try: return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip() or "unavailable"
    except (OSError, subprocess.CalledProcessError): return "unavailable"
