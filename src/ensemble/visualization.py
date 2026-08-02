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
