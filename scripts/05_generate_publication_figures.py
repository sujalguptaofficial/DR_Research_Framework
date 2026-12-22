"""Step 05: Generate high-resolution publication figures for final model diagnostics."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import auc, average_precision_score, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parent.parent
FINAL_EXP = ROOT / "outputs" / "final_model"
CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 300 DPI confusion matrix, ROC, and precision-recall figures."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=FINAL_EXP,
        help="Base output directory under which figures/ will be saved.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory containing test_probabilities.npy and test_labels.npy.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.output_dir
    if args.results_dir is not None:
        results_dir = args.results_dir
    elif (out_dir / "results/test_probabilities.npy").is_file():
        results_dir = out_dir / "results"
    else:
        results_dir = FINAL_EXP / "results"

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    p_tta = np.load(results_dir / "test_probabilities.npy")
    y_test = np.load(results_dir / "test_labels.npy")
    preds = p_tta.argmax(axis=1)
    oh = label_binarize(y_test, classes=np.arange(len(CLASSES)))

    cm = confusion_matrix(y_test, preds, labels=[0, 1, 2, 3, 4])
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=ax,
    )
    ax.set_title("Confusion Matrix on Clean Test Set (N = 339)", fontsize=14, pad=12)
    ax.set_ylabel("True Grade", fontsize=12)
    ax.set_xlabel("Predicted Grade", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    aucs = []
    for idx, class_name in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(oh[:, idx], p_tta[:, idx])
        roc_auc = float(auc(fpr, tpr))
        aucs.append(roc_auc)
        ax.plot(fpr, tpr, lw=2.2, label=f"Grade {idx} - {class_name} (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=1.6, linestyle="--", label="Chance (AUC = 0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.03])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(
        f"One-vs-Rest ROC Curves on Clean Test Set (Macro AUC = {np.mean(aucs):.3f})",
        fontsize=13,
    )
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_curve.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    aps = []
    for idx, class_name in enumerate(CLASSES):
        prec, rec, _ = precision_recall_curve(oh[:, idx], p_tta[:, idx])
        ap = float(average_precision_score(oh[:, idx], p_tta[:, idx]))
        aps.append(ap)
        ax.plot(rec, prec, lw=2.2, label=f"Grade {idx} - {class_name} (AP = {ap:.3f})")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.03])
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(
        f"Precision-Recall Curves on Clean Test Set (Macro AP = {np.mean(aps):.3f})",
        fontsize=13,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9.5)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "precision_recall_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved publication figures to {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
