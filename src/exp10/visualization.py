"""Publication figures from saved EXP09 probabilities and features."""
from pathlib import Path
import matplotlib.pyplot as plt, numpy as np, seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

def _save(fig, path, dpi):
    fig.tight_layout(); fig.savefig(path, dpi=dpi, bbox_inches='tight'); plt.close(fig)

def generate(y, p, features, model, out: Path, dpi=300):
    out.mkdir(parents=True, exist_ok=True); c=p.shape[1]; pred=p.argmax(1); e=label_binarize(y, classes=np.arange(c)); cm=confusion_matrix(y,pred,labels=list(range(c)))
    for values,name,title,fmt in ((cm,'confusion_matrix.png','Confusion matrix','d'),(cm/np.maximum(cm.sum(1,keepdims=True),1),'normalized_confusion_matrix.png','Normalized confusion matrix','.2f')):
        fig,ax=plt.subplots(figsize=(7,6)); sns.heatmap(values,annot=True,fmt=fmt,cmap='Blues',ax=ax); ax.set(xlabel='Predicted',ylabel='True',title=title); _save(fig,out/name,dpi)
    fig,ax=plt.subplots(figsize=(8,6));
    for i in range(c):
        if 0<e[:,i].sum()<len(y): x,z,_=roc_curve(e[:,i],p[:,i]); ax.plot(x,z,label=f'Class {i} AUC={auc(x,z):.3f}')
    ax.plot([0,1],[0,1],'k--'); ax.legend(); ax.set(xlabel='False positive rate',ylabel='True positive rate',title='One-vs-Rest ROC'); _save(fig,out/'roc_curve.png',dpi)
    fig,ax=plt.subplots(figsize=(8,6));
    for i in range(c):
        if e[:,i].sum(): x,z,_=precision_recall_curve(e[:,i],p[:,i]); ax.plot(z,x,label=f'Class {i}')
    ax.legend(); ax.set(xlabel='Recall',ylabel='Precision',title='One-vs-Rest Precision-Recall'); _save(fig,out/'precision_recall_curve.png',dpi)
    conf=p.max(1); correct=pred==y; bins=np.linspace(0,1,11); acc=[]; con=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        mask=(conf>lo)&(conf<=hi)
        if mask.any(): acc.append(correct[mask].mean()); con.append(conf[mask].mean())
    for name,title in [('calibration_curve.png','Calibration curve'),('reliability_diagram.png','Reliability diagram')]:
        fig,ax=plt.subplots(figsize=(7,6)); ax.plot(con,acc,'o-',label='Model'); ax.plot([0,1],[0,1],'k--',label='Perfect'); ax.legend(); ax.set(xlabel='Confidence',ylabel='Accuracy',title=title); _save(fig,out/name,dpi)
    for name,title in [('prediction_confidence_histogram.png','Prediction confidence'),('probability_distribution.png','Probability distribution')]:
        fig,ax=plt.subplots(figsize=(8,5)); ax.hist(conf,bins=10,color='steelblue'); ax.set(xlabel='Maximum probability',ylabel='Count',title=title); _save(fig,out/name,dpi)
    fig,ax=plt.subplots(figsize=(8,5)); ax.boxplot([conf[correct],conf[~correct]] if (~correct).any() else [conf[correct]]); ax.set_xticks([1,2] if (~correct).any() else [1]); ax.set_xticklabels(['Correct','Incorrect'] if (~correct).any() else ['Correct']); ax.set_ylabel('Maximum probability'); ax.set_title('Confidence by correctness'); _save(fig,out/'confidence_boxplot.png',dpi)
    fig,ax=plt.subplots(figsize=(8,5)); ax.hist(conf[correct],alpha=.7,label='Correct'); ax.hist(conf[~correct],alpha=.7,label='Incorrect'); ax.legend(); ax.set_title('Correct vs incorrect confidence'); _save(fig,out/'correct_vs_incorrect_confidence.png',dpi)
    if model is not None and hasattr(model,'feature_importances_'):
        imp=np.asarray(model.feature_importances_,float); order=np.argsort(imp)[-30:]; fig,ax=plt.subplots(figsize=(10,7)); ax.barh(np.arange(len(order)),imp[order]); ax.set_yticks(np.arange(len(order))); ax.set_yticklabels([f'feature_{i}' for i in order]); ax.set_title('LightGBM feature importance'); _save(fig,out/'feature_importance.png',dpi); cum=np.cumsum(np.sort(imp)[::-1])/max(imp.sum(),1); fig,ax=plt.subplots(figsize=(8,5)); ax.plot(np.arange(1,len(cum)+1),cum); ax.set_title('Cumulative feature importance'); _save(fig,out/'cumulative_feature_importance.png',dpi)
    if features is not None and len(features)>3:
        sample=features[:min(len(features),2000)]; z=PCA(2,random_state=42).fit_transform(sample); fig,ax=plt.subplots(figsize=(8,6)); ax.scatter(z[:,0],z[:,1],c=y[:len(z)],s=8,cmap='viridis'); ax.set_title('PCA feature projection'); _save(fig,out/'pca.png',dpi); z=TSNE(2,random_state=42,init='pca',learning_rate='auto',perplexity=min(30,len(sample)-1)).fit_transform(sample); fig,ax=plt.subplots(figsize=(8,6)); ax.scatter(z[:,0],z[:,1],c=y[:len(z)],s=8,cmap='viridis'); ax.set_title('t-SNE feature projection'); _save(fig,out/'tsne.png',dpi); corr=np.corrcoef(sample[:,:min(50,sample.shape[1])].T); fig,ax=plt.subplots(figsize=(8,7)); sns.heatmap(corr,cmap='vlag',center=0,ax=ax); ax.set_title('Feature correlation'); _save(fig,out/'feature_correlation_heatmap.png',dpi); sim=np.corrcoef(sample[:min(100,len(sample))]); fig,ax=plt.subplots(figsize=(8,7)); sns.heatmap(sim,cmap='viridis',xticklabels=False,yticklabels=False,ax=ax); ax.set_title('Feature similarity'); _save(fig,out/'feature_similarity_heatmap.png',dpi)
