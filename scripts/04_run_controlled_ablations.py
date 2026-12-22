"""Step 04: Execute EXP12 controlled 2x2x2 factorial ablation and paired bootstrap validation."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.EXP12.run import main


if __name__ == "__main__":
    raise SystemExit(main())
