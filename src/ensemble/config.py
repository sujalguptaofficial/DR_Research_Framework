"""EXP09 configuration."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml

class EXP09ConfigurationError(ValueError): pass

@dataclass(frozen=True)
class EXP09Config:
    root: Path; path: Path; seed: int; folds: int; inputs: dict[str, Path]; output: Path; model: dict[str, Any]; tta: dict[str, Any]
    def resolved(self): return {"seed": self.seed, "folds": self.folds, "inputs": {k: str(v) for k,v in self.inputs.items()}, "output_dir": str(self.output), "model": self.model, "tta": self.tta}

def load_config(path: Path, root: Path) -> EXP09Config:
    root=Path(root).resolve(); path=Path(path).resolve(); raw=yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        exp, ins = raw["experiment"], raw["inputs"]
        if exp["milestone"] != 9 or exp["folds"] != 3: raise ValueError
        names=("train_features","train_labels","validation_features","validation_labels","test_features","test_labels")
        resolved={n:(root/ins[n]).resolve() for n in names}
        for p in resolved.values(): p.relative_to(root)
        output=(root/raw["output_dir"]).resolve(); output.relative_to(root); model=dict(raw["model"])
        if raw.get("tta",{}).get("enabled") and set(raw["tta"].get("feature_transforms",[])) != {"identity"}: raise ValueError("Image TTA is unavailable for feature-only inputs")
    except (KeyError, TypeError, ValueError) as error: raise EXP09ConfigurationError("Invalid EXP09 configuration") from error
    return EXP09Config(root,path,exp["seed"],exp["folds"],resolved,output,model,raw.get("tta",{"enabled":False,"feature_transforms":["identity"]}))
