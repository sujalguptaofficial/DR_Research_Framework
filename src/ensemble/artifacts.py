from dataclasses import dataclass
from pathlib import Path
from src.ensemble.config import EXP09Config

@dataclass(frozen=True)
class EXP09Artifacts:
    root: Path
    @classmethod
    def from_config(cls,c): return cls(c.output)
    def create(self):
        for d in (self.root/self_name for self_name in ("models","oof","figures")): d.mkdir(parents=True,exist_ok=True)
        self.root.mkdir(parents=True,exist_ok=True)
