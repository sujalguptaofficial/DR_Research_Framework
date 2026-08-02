"""Read-only EXP10 evaluation, statistics, and publication artifacts."""
from __future__ import annotations
import hashlib, json, logging, platform, random, subprocess, sys
from pathlib import Path
import joblib, lightgbm, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, log_loss, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import label_binarize
from src.training.reporting import write_json
LOGGER=logging.getLogger(__name__)

def generate_statistics(y, p, statistics_dir, iterations=1000, seed=42):
    """Write deterministic bootstrap and confidence-interval artifacts."""
    statistics_dir.mkdir(parents=True, exist_ok=True)
    rng=np.random.default_rng(seed); n=len(y); scores={"accuracy":[],"macro_f1":[]}
    for _ in range(int(iterations)):
        indices=rng.integers(0,n,n); sample_y=y[indices]; sample_p=p[indices]; sample_pred=sample_p.argmax(1)
        scores["accuracy"].append(float(accuracy_score(sample_y,sample_pred))); scores["macro_f1"].append(float(f1_score(sample_y,sample_pred,average="macro",zero_division=0)))
    confidence_intervals={name:{"mean":float(np.mean(values)),"std":float(np.std(values,ddof=1)),"lower":float(np.quantile(values,.025)),"upper":float(np.quantile(values,.975))} for name,values in scores.items()}
    write_json({"iterations":int(iterations),"seed":int(seed),"metrics":confidence_intervals},statistics_dir/"bootstrap_results.json")
    write_json(confidence_intervals,statistics_dir/"confidence_intervals.json")
    write_json({"available":False,"reason":"No aligned comparison probability matrix for another milestone was supplied; McNemar test was not fabricated."},statistics_dir/"significance_tests.json")
    return {"status":"completed","files":["bootstrap_results.json","confidence_intervals.json","significance_tests.json"]}

def validate(cfg):
    for name,path in cfg['inputs'].items():
        if not Path(path).is_file(): raise FileNotFoundError(f"EXP10 input missing: {path}")
    y=np.load(cfg['inputs']['test_labels'],allow_pickle=False).astype(int); p=np.load(cfg['inputs']['exp09_probabilities'],allow_pickle=False)
    if p.ndim!=2 or len(y)!=len(p) or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-6): raise ValueError("EXP10 probability validation failed")
    pred=p.argmax(1); ids=pd.read_csv(cfg['inputs']['exp09_predictions'])['sample_id'].to_numpy()
    if len(np.unique(ids))!=len(ids) or len(ids)!=len(y): raise ValueError("EXP10 prediction IDs are duplicated or misaligned")
    return y,p,pred

def evaluate(y,p):
    c=p.shape[1]; pred=p.argmax(1); e=label_binarize(y,classes=np.arange(c)); ma=precision_recall_fscore_support(y,pred,average='macro',zero_division=0); we=precision_recall_fscore_support(y,pred,average='weighted',zero_division=0); per=precision_recall_fscore_support(y,pred,labels=list(range(c)),average=None,zero_division=0); cm=confusion_matrix(y,pred,labels=list(range(c))); rows=[]
    for i in range(c):
        tp=cm[i,i]; fn=cm[i].sum()-tp; fp=cm[:,i].sum()-tp; tn=cm.sum()-tp-fn-fp; rows.append({'class':i,'precision':float(per[0][i]),'recall':float(per[1][i]),'f1':float(per[2][i]),'specificity':float(tn/max(tn+fp,1)),'support':int(cm[i].sum())})
    out={'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'macro_precision':float(ma[0]),'macro_recall':float(ma[1]),'macro_f1':float(ma[2]),'weighted_precision':float(we[0]),'weighted_recall':float(we[1]),'weighted_f1':float(we[2]),'qwk':float(cohen_kappa_score(y,pred,weights='quadratic')),'cohen_kappa':float(cohen_kappa_score(y,pred)),'mcc':float(matthews_corrcoef(y,pred)),'log_loss':float(log_loss(y,p,labels=list(range(c)))),'macro_roc_auc':float(roc_auc_score(e,p,average='macro')),'weighted_roc_auc':float(roc_auc_score(e,p,average='weighted')),'macro_ap':float(average_precision_score(e,p,average='macro')),'weighted_ap':float(average_precision_score(e,p,average='weighted')),'confusion_matrix':cm.tolist(),'per_class':rows}
    return out

def run(cfg, out):
    random.seed(cfg['experiment']['seed']); np.random.seed(cfg['experiment']['seed']); y,p,pred=validate(cfg); m=evaluate(y,p); out.mkdir(parents=True,exist_ok=True); (out/'publication_tables').mkdir(exist_ok=True); (out/'statistics').mkdir(exist_ok=True); (out/'figures').mkdir(exist_ok=True)
    write_json(m,out/'metrics.json'); write_json({'input_validation':'passed','probability_shape':list(p.shape),'duplicate_sample_ids':0,'optional_gradcam':'skipped: no image tensor contract','optional_attention':'skipped: no exported attention weights'},out/'visualization_manifest.json'); write_json({'seed':cfg['experiment']['seed'],'python':sys.version,'numpy':np.__version__,'lightgbm':lightgbm.__version__,'os':platform.platform()},out/'reproducibility_manifest.json'); pd.DataFrame(m['per_class']).to_csv(out/'per_class_metrics.csv',index=False)
    for name,frame in [('overall_metrics',pd.DataFrame([{'metric':k,'value':v} for k,v in m.items() if not isinstance(v,(list,dict))])),('per_class_metrics',pd.DataFrame(m['per_class']))]: frame.to_csv(out/'publication_tables'/f'{name}.csv',index=False); (out/'publication_tables'/f'{name}.md').write_text(frame.to_markdown(index=False),encoding='utf-8')
    conf=p.max(1); pd.DataFrame({'sample_id':np.arange(len(y)),'true_label':y,'predicted_label':pred,'confidence':conf,'correct':pred==y,'entropy':-(p*np.log(np.clip(p,1e-12,1))).sum(1)}).to_csv(out/'failure_analysis.csv',index=False); pd.DataFrame({'confidence':conf,'correct':pred==y}).to_csv(out/'confidence_distribution.csv',index=False); write_json({'ece':float(np.mean(np.abs((pred==y)-conf))),'brier_score':float(np.mean(np.sum((p-label_binarize(y,classes=np.arange(p.shape[1])))**2,axis=1)))},out/'calibration_report.json')
    from src.exp10.visualization import generate
    features_path=cfg['inputs'].get('exp09_features'); model_path=cfg['inputs'].get('exp09_model'); features=np.load(features_path,allow_pickle=False) if features_path and Path(features_path).is_file() else None; model=joblib.load(model_path) if model_path and Path(model_path).is_file() else None
    statistics_status=generate_statistics(y,p,out/'statistics',cfg['experiment'].get('bootstrap_iterations',1000),cfg['experiment'].get('seed',42)); write_json({'generated_figures':[],'statistics':statistics_status,'skipped':{'gradcam':'No image tensor contract','attention':'No exported attention weights','umap':'Optional dependency not required'}},out/'visualization_manifest.json'); generate(y,p,features,model,out/'figures',cfg['experiment'].get('dpi',300)); write_json({'generated_figures':sorted(x.name for x in (out/'figures').glob('*.png')),'statistics':statistics_status,'skipped':{'gradcam':'No image tensor contract','attention':'No exported attention weights','umap':'Optional dependency not required'}},out/'visualization_manifest.json')
