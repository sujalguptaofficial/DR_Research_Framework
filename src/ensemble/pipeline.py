"""Leakage-safe LightGBM cross-validation and final inference."""
from __future__ import annotations
import json, platform, subprocess, time
from pathlib import Path
import joblib, lightgbm as lgb, numpy as np
from imblearn.combine import SMOTEENN
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, classification_report, balanced_accuracy_score, cohen_kappa_score, matthews_corrcoef
from sklearn.preprocessing import label_binarize
from src.ensemble.artifacts import EXP09Artifacts
from src.ensemble.config import EXP09Config
from src.lightgbm_meta.pipeline import build_model
from src.training.reporting import write_json

def load_data(c: EXP09Config):
    a={k:np.asarray(np.load(p,allow_pickle=False,mmap_mode="r")) for k,p in c.inputs.items()}
    tx,ty,vx,vy,xx,xy=(a[k].astype(np.float32 if "features" in k else np.int32) for k in ("train_features","train_labels","validation_features","validation_labels","test_features","test_labels"))
    if any(x.ndim!=2 or x.shape[1]!=tx.shape[1] or not np.isfinite(x).all() for x in (tx,vx,xx)): raise ValueError("Invalid EXP09 feature matrices")
    if any(len(x)!=len(y) for x,y in ((tx,ty),(vx,vy),(xx,xy))): raise ValueError("Feature/label alignment failed")
    return tx,ty,vx,vy,xx,xy

def validate_probabilities(p, rows, classes):
    p=np.asarray(p,float)
    if p.shape!=(rows,classes) or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-6): raise ValueError("Invalid probability matrix")
    return p

def metrics(y,p,classes):
    p=validate_probabilities(p,len(y),classes); pred=p.argmax(1); enc=label_binarize(y,classes=np.arange(classes)); out={"accuracy":float(accuracy_score(y,pred)),"macro_f1":float(f1_score(y,pred,average="macro")),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),"cohen_kappa":float(cohen_kappa_score(y,pred)),"matthews_corrcoef":float(matthews_corrcoef(y,pred)),"confusion_matrix":confusion_matrix(y,pred,labels=list(range(classes))).tolist()}
    try: out["macro_roc_auc"]=float(roc_auc_score(enc,p,average="macro"))
    except ValueError: out["macro_roc_auc"]=float("nan")
    out["macro_ap"]=float(average_precision_score(enc,p,average="macro")); return out

def run_cv(c,cfg,tx,ty,vx,vy):
    skf=StratifiedKFold(n_splits=c.folds,shuffle=True,random_state=c.seed); oof=np.zeros((len(tx),c.model.get("num_classes",5)),float); fold_metrics=[]; started=time.perf_counter()
    for fold,(train_idx,val_idx) in enumerate(skf.split(tx,ty),1):
        if set(train_idx)&set(val_idx): raise RuntimeError("Fold isolation violated")
        resampled_x, resampled_y = SMOTEENN(random_state=c.seed).fit_resample(tx[train_idx], ty[train_idx])
        model=build_model(cfg); model.fit(resampled_x,resampled_y); p=validate_probabilities(model.predict_proba(tx[val_idx]),len(val_idx),cfg.model.get("num_classes",5)); oof[val_idx]=p
        d=cfg.output/f"models/fold{fold}"; d.mkdir(parents=True,exist_ok=True); joblib.dump(model,d/"lightgbm.pkl"); np.save(cfg.output/f"models/fold{fold}_probabilities.npy",p); m=metrics(ty[val_idx],p,cfg.model.get("num_classes",5)); write_json(m,cfg.output/f"models/fold{fold}_metrics.json"); fold_metrics.append(m)
    write_json({k:{"mean":float(np.nanmean([m[k] for m in fold_metrics])),"std":float(np.nanstd([m[k] for m in fold_metrics])),"ci95":float(1.96*np.nanstd([m[k] for m in fold_metrics])/np.sqrt(c.folds))} for k in ("accuracy","macro_f1","macro_roc_auc","macro_ap")},cfg.output/"cv_summary.json")
    write_json({"fold_training_seconds":time.perf_counter()-started,"cross_validation_seconds":time.perf_counter()-started},cfg.output/"runtime_report.json"); return oof,fold_metrics
