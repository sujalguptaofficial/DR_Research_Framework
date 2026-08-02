"""EXP09 publication figures."""
from pathlib import Path
import matplotlib.pyplot as plt, numpy as np, seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score
from sklearn.preprocessing import label_binarize
from src.visualization.style import set_publication_style

def figures(y,p,model,output,prefix=""):
    set_publication_style(); output.mkdir(parents=True,exist_ok=True); c=p.shape[1]; e=label_binarize(y,classes=np.arange(c)); cm=np.asarray(__import__('sklearn.metrics',fromlist=['confusion_matrix']).confusion_matrix(y,p.argmax(1),labels=list(range(c))))
    for x,n,t,f in ((cm,"confusion_matrix.png","Confusion Matrix","d"),(cm/np.maximum(cm.sum(1,keepdims=True),1),"normalized_confusion_matrix.png","Normalized Confusion Matrix",".2f")):
        fig,ax=plt.subplots(figsize=(7,6)); sns.heatmap(x,annot=True,fmt=f,cmap='Blues',ax=ax); ax.set_title(t); fig.savefig(output/(prefix+n),dpi=600,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6));
    for i in range(c):
        if 0<e[:,i].sum()<len(e): q,r,_=roc_curve(e[:,i],p[:,i]); ax.plot(q,r,label=f'Class {i} (AUC={auc(q,r):.3f})')
    ax.plot([0,1],[0,1],'k--',label='chance'); ax.legend(); ax.set_title('One-vs-Rest ROC'); fig.savefig(output/(prefix+'roc_curve.png'),dpi=600,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6));
    for i in range(c):
        if e[:,i].sum(): q,r,_=precision_recall_curve(e[:,i],p[:,i]); ax.plot(r,q,label=f'Class {i} (AP={average_precision_score(e[:,i],p[:,i]):.3f})')
    ax.legend(); ax.set_title('One-vs-Rest Precision-Recall'); fig.savefig(output/(prefix+'precision_recall_curve.png'),dpi=600,bbox_inches='tight'); plt.close(fig)
    if model is not None:
        importance = np.asarray(model.feature_importances_, dtype=float)
        if importance.ndim != 1 or not np.isfinite(importance).all(): raise ValueError("Invalid LightGBM feature importance")
        order = np.argsort(importance)[-30:]; fig, ax = plt.subplots(figsize=(10,7)); ax.barh(np.arange(len(order)), importance[order]); ax.set_yticks(np.arange(len(order)), [f"feature_{i}" for i in order]); ax.set_xlabel("Native LightGBM importance"); ax.set_title("Top feature importance"); fig.tight_layout(); fig.savefig(output/(prefix+"feature_importance.png"),dpi=600); plt.close(fig)
    confidence = p.max(axis=1); correct = p.argmax(axis=1) == y
    fig, ax = plt.subplots(figsize=(8,5)); ax.hist(confidence[correct], bins=10, alpha=.7, label="correct"); ax.hist(confidence[~correct], bins=10, alpha=.7, label="incorrect"); ax.set_xlabel("Maximum probability"); ax.set_ylabel("Count"); ax.set_title("Prediction confidence"); ax.legend(); fig.savefig(output/(prefix+"prediction_confidence_histogram.png"),dpi=600); plt.close(fig)
    bins = np.linspace(0, 1, 11); centers=[]; accuracies=[]; confidences=[]
    for low, high in zip(bins[:-1], bins[1:]):
        mask=(confidence>low)&(confidence<=high)
        if mask.any(): centers.append((low+high)/2); accuracies.append(correct[mask].mean()); confidences.append(confidence[mask].mean())
    fig, ax = plt.subplots(figsize=(7,6)); ax.plot(confidences,accuracies,"o-",label="model"); ax.plot([0,1],[0,1],"k--",label="perfect calibration"); ax.set(xlabel="Mean confidence",ylabel="Accuracy",title="Calibration curve"); ax.legend(); fig.savefig(output/(prefix+"calibration_curve.png"),dpi=600); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,5)); ax.hist(confidence,bins=10,color="steelblue",alpha=.8); ax.set(xlabel="Maximum probability",ylabel="Count",title="Probability distribution"); fig.savefig(output/(prefix+"probability_distribution.png"),dpi=600); plt.close(fig)
    box_data = [confidence[correct], confidence[~correct]] if (~correct).any() else [confidence[correct]]
    box_labels = ["Correct", "Incorrect"] if (~correct).any() else ["Correct"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(box_data)
    ax.set_xticks(np.arange(1, len(box_labels) + 1))
    ax.set_xticklabels(box_labels)
    ax.set(ylabel="Maximum probability", title="Correct vs incorrect confidence")
    fig.savefig(output / (prefix + "correct_vs_incorrect_confidence.png"), dpi=600)
    plt.close(fig)
