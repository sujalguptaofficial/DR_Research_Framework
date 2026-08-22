import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, roc_curve, auc

ROOT = Path(__file__).resolve().parent.parent
FINAL_EXP = ROOT / "outputs/final_model"

def main():
    print("1. Loading test probabilities and labels...")
    p_tta = np.load(FINAL_EXP / "results/test_probabilities.npy")
    y_test = np.load(FINAL_EXP / "results/test_labels.npy")
    preds = p_tta.argmax(axis=1)
    
    classes = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
    
    print("2. Generating Confusion Matrix...")
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes,
                yticklabels=classes)
    plt.title("Confusion Matrix: LightGBM + SMOTEENN + TTA", fontsize=14, pad=15)
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(FINAL_EXP / "figures/confusion_matrix.png", dpi=300)
    plt.close()
    
    print("3. Generating ROC Curve...")
    plt.figure(figsize=(10, 8))
    
    for i, class_name in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_test == i, p_tta[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{class_name} (AUC = {roc_auc:.3f})')
        
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve: LightGBM + SMOTEENN + TTA', fontsize=14)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FINAL_EXP / "figures/roc_curve.png", dpi=300)
    plt.close()
    
    print("4. Done generating figures.")

if __name__ == "__main__":
    main()
