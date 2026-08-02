"""Centralized, EXP05-only artifact locations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.feature_extraction.config import EXP05Config


@dataclass(frozen=True)
class EXP05Artifacts:
    """All paths produced by EXP05, deliberately excluding the EXP04 tree."""

    root: Path
    resnet_features_dir: Path
    densenet_features_dir: Path
    fused_features_dir: Path
    labels_dir: Path
    ids_dir: Path
    reports_dir: Path
    cache_dir: Path
    log_path: Path
    config_copy_path: Path
    output_readme_path: Path
    metadata_path: Path
    statistics_path: Path
    validation_path: Path
    checksums_path: Path

    @classmethod
    def from_config(cls, config: EXP05Config) -> "EXP05Artifacts":
        """Build the fixed output contract below ``outputs/EXP05``."""

        root = config.output_dir
        features = root / "features"
        reports = root / "reports"
        return cls(
            root=root,
            resnet_features_dir=features / "resnet50",
            densenet_features_dir=features / "densenet121",
            fused_features_dir=features / "fused",
            labels_dir=root / "labels",
            ids_dir=root / "ids",
            reports_dir=reports,
            cache_dir=root / "cache",
            log_path=root / "logs" / "feature_extraction.log",
            config_copy_path=root / "config.yaml",
            output_readme_path=root / "README.md",
            metadata_path=reports / "feature_metadata.json",
            statistics_path=reports / "feature_statistics.json",
            validation_path=reports / "feature_validation.json",
            checksums_path=reports / "checksums.json",
        )

    def backbone_path(self, backbone: str, split: str) -> Path:
        """Return one backbone matrix path for ``train``, ``validation``, or ``test``."""

        directory = {
            "resnet50": self.resnet_features_dir,
            "densenet121": self.densenet_features_dir,
        }[backbone]
        return directory / f"{split}_features.npy"

    def fused_path(self, split: str, normalized: bool) -> Path:
        """Return a raw or post-concatenation L2-normalized feature path."""

        suffix = "l2" if normalized else "raw"
        return self.fused_features_dir / f"{split}_features_{suffix}.npy"

    def labels_path(self, split: str) -> Path:
        return self.labels_dir / f"{split}_labels.npy"

    def ids_path(self, split: str) -> Path:
        return self.ids_dir / f"{split}_ids.csv"

    def create_directories(self) -> None:
        """Create all directories needed for an extraction run."""

        for directory in (
            self.resnet_features_dir,
            self.densenet_features_dir,
            self.fused_features_dir,
            self.labels_dir,
            self.ids_dir,
            self.reports_dir,
            self.cache_dir,
            self.log_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


__all__ = ["EXP05Artifacts"]
