from dataclasses import dataclass
from pathlib import Path
from src.ensemble.config import EXP09Config

@dataclass(frozen=True)
class EXP09Artifacts:
    root: Path
    oof: Path
    models: Path
    figures: Path
    logs: Path
    @classmethod
    def from_config(cls,c): return cls(c.output, c.output/"oof", c.output/"models", c.output/"figures", c.output/"logs")
    def create(self):
        for d in (self.root,self.oof,self.models,self.figures,self.logs): d.mkdir(parents=True,exist_ok=True)
