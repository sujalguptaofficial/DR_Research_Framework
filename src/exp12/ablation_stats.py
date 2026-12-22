"""Pure statistical, geometric, and resampling helpers for EXP12 validation."""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import EditedNearestNeighbours
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize

NUM_CLASSES = 5


def g_mean_score(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES) -> float:
    """Compute the multiclass geometric mean of per-class sensitivities."""
    _, rec, _, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        zero_division=0,
    )
    return float(np.prod(rec) ** (1.0 / num_classes))


def compute_ece_and_brier(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float]:
    """Compute Expected Calibration Error (10 equal-width bins) and multiclass Brier score."""
    num_classes = probs.shape[1]
    oh = label_binarize(y_true, classes=np.arange(num_classes))
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(edges[:-1], edges[1:]):
        mask = (conf > b0) & (conf <= b1) if b0 > 0.0 else (conf >= b0) & (conf <= b1)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece), brier


def run_smoteenn_with_stage_counts(
    features: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
    k_smote: int = 5,
    k_enn: int = 3,
    enn_sampling_strategy: str = "auto",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run SMOTE followed by ENN and return balanced arrays plus exact stage counts."""
    labels = np.asarray(labels, dtype=np.int32)
    counts_before = Counter(labels.tolist())
    singleton = {label: 2 for label, count in counts_before.items() if count == 1}
    smallest = min(max(count, 2) for count in counts_before.values())
    k_use = max(1, min(k_smote, smallest - 1))

    src_f, src_l = np.asarray(features, dtype=np.float32), labels
    if singleton:
        src_f, src_l = RandomOverSampler(
            sampling_strategy=singleton,
            random_state=seed,
        ).fit_resample(src_f, src_l)

    sm_f, sm_l = SMOTE(
        sampling_strategy="not majority",
        k_neighbors=k_use,
        random_state=seed,
    ).fit_resample(src_f, src_l)

    bal_f, bal_l = EditedNearestNeighbours(
        sampling_strategy=enn_sampling_strategy,
        n_neighbors=k_enn,
        kind_sel="all",
    ).fit_resample(sm_f, sm_l)

    diagnostics = {
        "before_total": int(len(labels)),
        "after_smote_total": int(len(sm_l)),
        "after_enn_total": int(len(bal_l)),
        "before_per_class": {str(k): int(v) for k, v in sorted(counts_before.items())},
        "after_smote_per_class": {str(k): int(v) for k, v in sorted(Counter(sm_l.tolist()).items())},
        "after_enn_per_class": {str(k): int(v) for k, v in sorted(Counter(bal_l.tolist()).items())},
    }
    return bal_f.astype(np.float32), bal_l.astype(np.int32), diagnostics


def compute_fold_smoteenn_counts(
    features: np.ndarray,
    labels: np.ndarray,
    n_splits: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Return exact fold-by-fold SMOTEENN class counts under StratifiedKFold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(features, labels), 1):
        _, _, diag = run_smoteenn_with_stage_counts(features[tr_idx], labels[tr_idx], seed=seed)
        diag["fold"] = fold_idx
        diag["validation_total"] = int(len(va_idx))
        rows.append(diag)
    return rows


def analyze_hypersphere_geometry(
    raw_l2_features: np.ndarray,
    balanced_features: np.ndarray,
) -> dict[str, float]:
    """Quantify off-hypersphere L2-norm shrinkage introduced by chordal SMOTE interpolation."""
    raw_norms = np.linalg.norm(raw_l2_features, axis=1)
    bal_norms = np.linalg.norm(balanced_features, axis=1)
    return {
        "raw_l2_norm_mean": float(np.mean(raw_norms)),
        "raw_l2_norm_min": float(np.min(raw_norms)),
        "balanced_l2_norm_mean": float(np.mean(bal_norms)),
        "balanced_l2_norm_std": float(np.std(bal_norms)),
        "balanced_l2_norm_min": float(np.min(bal_norms)),
        "fraction_norm_below_0.99": float(np.mean(bal_norms < 0.99)),
    }


def evaluate_multiclass_probabilities(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Compute overall and per-class metrics from class probability predictions."""
    num_classes = probs.shape[1]
    preds = probs.argmax(axis=1)
    oh = label_binarize(y_true, classes=np.arange(num_classes))
    prec, rec, f1s, sup = precision_recall_fscore_support(
        y_true,
        preds,
        labels=list(range(num_classes)),
        zero_division=0,
    )
    cm = confusion_matrix(y_true, preds, labels=list(range(num_classes)))
    ece, brier = compute_ece_and_brier(y_true, probs)

    per_class = []
    aucs = []
    aps = []
    for c in range(num_classes):
        tp = int(cm[c, c])
        fn = int(cm[c, :].sum() - tp)
        fp = int(cm[:, c].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        c_auc = float(roc_auc_score(oh[:, c], probs[:, c]))
        c_ap = float(average_precision_score(oh[:, c], probs[:, c]))
        aucs.append(c_auc)
        aps.append(c_ap)
        per_class.append(
            {
                "class": c,
                "support": int(sup[c]),
                "precision": float(prec[c]),
                "recall": float(rec[c]),
                "specificity": float(tn / max(tn + fp, 1)),
                "f1": float(f1s[c]),
                "roc_auc": c_auc,
                "pr_auc": c_ap,
            }
        )

    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, preds, weights="quadratic")),
        "g_mean": g_mean_score(y_true, preds, num_classes=num_classes),
        "macro_roc_auc": float(np.mean(aucs)),
        "weighted_roc_auc": float(roc_auc_score(oh, probs, average="weighted")),
        "macro_pr_auc": float(np.mean(aps)),
        "ece": ece,
        "brier": brier,
        "log_loss": float(log_loss(y_true, np.clip(probs, 1e-15, 1.0))),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute 95% percentile bootstrap confidence intervals across overall metrics."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    preds = probs.argmax(axis=1)
    num_classes = probs.shape[1]
    store: dict[str, list[float]] = {
        "accuracy": [],
        "balanced_accuracy": [],
        "macro_f1": [],
        "weighted_f1": [],
        "qwk": [],
        "g_mean": [],
    }
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt = y_true[idx]
        yp = preds[idx]
        store["accuracy"].append(float(accuracy_score(yt, yp)))
        store["balanced_accuracy"].append(float(balanced_accuracy_score(yt, yp)))
        store["macro_f1"].append(float(f1_score(yt, yp, average="macro", zero_division=0)))
        store["weighted_f1"].append(float(f1_score(yt, yp, average="weighted", zero_division=0)))
        store["qwk"].append(float(cohen_kappa_score(yt, yp, weights="quadratic")))
        store["g_mean"].append(g_mean_score(yt, yp, num_classes=num_classes))
    return {
        key: [
            float(np.percentile(np.sort(vals), 2.5)),
            float(np.percentile(np.sort(vals), 97.5)),
        ]
        for key, vals in store.items()
    }


def paired_bootstrap_difference(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap deltas (A minus B), 95% CIs, and two-sided p-values."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    num_classes = probs_a.shape[1]
    pa = probs_a.argmax(axis=1)
    pb = probs_b.argmax(axis=1)

    def _score(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
        _, rec, _, _ = precision_recall_fscore_support(
            yt,
            yp,
            labels=list(range(num_classes)),
            zero_division=0,
        )
        return {
            "accuracy": float(accuracy_score(yt, yp)),
            "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(yt, yp, average="weighted", zero_division=0)),
            "qwk": float(cohen_kappa_score(yt, yp, weights="quadratic")),
            "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
            "g_mean": float(np.prod(rec) ** (1.0 / num_classes)),
        }

    obs_a = _score(y_true, pa)
    obs_b = _score(y_true, pb)
    keys = list(obs_a.keys())
    deltas = {k: np.empty(n_boot, dtype=np.float64) for k in keys}

    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        sa = _score(y_true[idx], pa[idx])
        sb = _score(y_true[idx], pb[idx])
        for k in keys:
            deltas[k][b] = sa[k] - sb[k]

    summary: dict[str, Any] = {}
    for k in keys:
        arr = np.sort(deltas[k])
        p_le = float(np.mean(arr <= 0.0))
        p_ge = float(np.mean(arr >= 0.0))
        summary[k] = {
            "model_a": obs_a[k],
            "model_b": obs_b[k],
            "delta": float(obs_a[k] - obs_b[k]),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "p_two_sided": float(min(1.0, 2.0 * min(p_le, p_ge))),
        }
    return summary
