"""Run EXP10 without training any model."""
from pathlib import Path
import argparse,sys,yaml
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.exp10.pipeline import run
def main():
 p=argparse.ArgumentParser(); p.add_argument('--config',type=Path,default=ROOT/'configs/exp10_evaluation.yaml'); a=p.parse_args(); raw=yaml.safe_load(a.config.read_text()); raw['inputs']={k:(ROOT/v).resolve() for k,v in raw['inputs'].items()}; run(raw,ROOT/raw['output_dir'])
if __name__=='__main__': main()
