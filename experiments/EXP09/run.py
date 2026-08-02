"""Run EXP09 cross-validation, OOF generation, final retraining, and inference."""
from pathlib import Path
import argparse, shutil, sys, joblib, numpy as np
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.ensemble.config import load_config
from src.ensemble.artifacts import EXP09Artifacts
from src.ensemble.pipeline import load_data,run_cv,metrics,validate_probabilities
from imblearn.combine import SMOTEENN
from src.ensemble.visualization import figures
from src.lightgbm_meta.pipeline import build_model
from src.training.reporting import write_json
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,default=ROOT/'configs/exp09_ensemble.yaml'); ap.add_argument('--validate-only',action='store_true'); a=ap.parse_args(); c=load_config(a.config,ROOT); tx,ty,vx,vy,xx,xy=load_data(c); art=EXP09Artifacts.from_config(c); art.create()
    if a.validate_only: print('EXP09 inputs and configuration validated successfully.'); return 0
    shutil.copy2(c.path,c.output/'config.yaml'); oof,folds=run_cv(c,c,tx,ty,vx,vy); om=metrics(ty,oof,5); np.save(c.output/'oof/oof_probabilities.npy',oof); write_json(om,c.output/'oof/oof_metrics.json'); figures(ty,oof,None,c.output/'oof/','oof_'); np.savetxt(c.output/'oof/oof_predictions.csv',np.c_[np.arange(len(ty)),ty,oof.argmax(1),oof.max(1)],delimiter=',',header='sample_id,true_label,predicted_label,confidence',comments='')
    final_x, final_y = SMOTEENN(random_state=c.seed).fit_resample(tx, ty); model=build_model(c); model.fit(final_x,final_y); p=validate_probabilities(model.predict_proba(xx),len(xx),5); d=c.output/'models/final_model'; d.mkdir(parents=True,exist_ok=True); joblib.dump(model,d/'lightgbm.pkl'); np.save(c.output/'final_probabilities.npy',p); write_json(metrics(xy,p,5),c.output/'final_metrics.json'); np.savetxt(c.output/'final_predictions.csv',np.c_[np.arange(len(xy)),xy,p.argmax(1),p.max(1)],delimiter=',',header='sample_id,true_label,predicted_label,confidence',comments=''); figures(xy,p,model,c.output/'figures/'); write_json(c.resolved(),c.output/'manifest.json'); return 0
if __name__=='__main__': raise SystemExit(main())
