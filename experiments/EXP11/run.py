"""Create the final read-only reproducibility package."""
from pathlib import Path
import sys, yaml
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.exp11.package import run

if __name__ == "__main__":
    config = yaml.safe_load((ROOT / "configs/exp11_package.yaml").read_text(encoding="utf-8"))
    run(ROOT, config)
