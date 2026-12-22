"""SHA-256 duplicate, label-conflict, and split-disjointness audit for APTOS 2019."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


def compute_file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of raw file bytes."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_rgb_pixel_sha256(path: Path) -> str:
    """Return the SHA-256 digest of decoded RGB uint8 pixels plus image shape."""
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    hasher = hashlib.sha256()
    hasher.update(f"{arr.shape[0]}x{arr.shape[1]}x{arr.shape[2]}:".encode("ascii"))
    hasher.update(arr.tobytes())
    return hasher.hexdigest()


def index_raw_pngs(raw_dir: Path) -> dict[str, Path]:
    """Map image stem (`id_code`) to PNG file path across raw subdirectories."""
    mapping: dict[str, Path] = {}
    for png in sorted(raw_dir.rglob("*.png")):
        mapping.setdefault(png.stem, png)
    return mapping


def audit_raw_and_clean_splits(
    project_root: Path,
    verify_rgb_pixels: bool = False,
) -> dict[str, Any]:
    """Audit raw APTOS 2019 splits and verify clean deduplicated split manifests."""
    raw_dir = project_root / "dataset" / "raw"
    splits_dir = project_root / "dataset" / "splits"
    png_map = index_raw_pngs(raw_dir)

    raw_records: list[dict[str, Any]] = []
    for split_name, csv_name in [
        ("train", "train.csv"),
        ("valid", "valid.csv"),
        ("test", "test.csv"),
    ]:
        csv_path = raw_dir / csv_name
        if not csv_path.is_file():
            continue
        df = pd.read_csv(csv_path)
        for row in df.itertuples(index=False):
            img_id = str(getattr(row, "id_code"))
            diag = int(getattr(row, "diagnosis"))
            img_path = png_map.get(img_id)
            if img_path is None:
                raise FileNotFoundError(f"Missing raw PNG for id_code={img_id}")
            digest = compute_file_sha256(img_path)
            rgb_digest = compute_rgb_pixel_sha256(img_path) if verify_rgb_pixels else digest
            raw_records.append(
                {
                    "id_code": img_id,
                    "diagnosis": diag,
                    "raw_split": split_name,
                    "sha256": digest,
                    "rgb_sha256": rgb_digest,
                }
            )

    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in raw_records:
        by_sha[rec["sha256"]].append(rec)

    duplicate_groups = [grp for grp in by_sha.values() if len(grp) > 1]
    conflicting_groups = [
        grp for grp in duplicate_groups if len({r["diagnosis"] for r in grp}) > 1
    ]
    cs_pairs = sum(
        1
        for grp in duplicate_groups
        for a, b in combinations(grp, 2)
        if a["raw_split"] != b["raw_split"]
    )
    cs_conf_pairs = sum(
        1
        for grp in duplicate_groups
        for a, b in combinations(grp, 2)
        if a["raw_split"] != b["raw_split"] and a["diagnosis"] != b["diagnosis"]
    )
    wt_groups = sum(
        1 for grp in duplicate_groups if sum(1 for r in grp if r["raw_split"] == "train") >= 2
    )
    wt_excess = sum(
        max(0, sum(1 for r in grp if r["raw_split"] == "train") - 1)
        for grp in duplicate_groups
    )
    wt_conf_pairs = sum(
        1
        for grp in duplicate_groups
        for a, b in combinations(grp, 2)
        if a["raw_split"] == "train" and b["raw_split"] == "train" and a["diagnosis"] != b["diagnosis"]
    )

    clean_summary: dict[str, Any] = {}
    clean_sha_sets: dict[str, set[str]] = {}
    for split_name, csv_name in [
        ("train", "train_ids.csv"),
        ("validation", "validation_ids.csv"),
        ("test", "test_ids.csv"),
    ]:
        clean_csv = splits_dir / csv_name
        if not clean_csv.is_file():
            continue
        cdf = pd.read_csv(clean_csv)
        shas = set()
        has_sha_col = "sha256" in cdf.columns
        for row in cdf.itertuples(index=False):
            img_id = str(getattr(row, "id_code"))
            manifest_sha = str(getattr(row, "sha256")) if has_sha_col else None
            if img_id in png_map:
                disk_sha = compute_file_sha256(png_map[img_id])
                if manifest_sha is not None and disk_sha != manifest_sha:
                    raise ValueError(
                        f"SHA-256 mismatch for {img_id} in {csv_name}: "
                        f"manifest={manifest_sha}, disk={disk_sha}"
                    )
                shas.add(disk_sha)
            elif manifest_sha is not None:
                shas.add(manifest_sha)
        clean_sha_sets[split_name] = shas
        clean_summary[split_name] = {
            "rows": int(len(cdf)),
            "unique_sha256": int(len(shas)) if shas else int(cdf["id_code"].nunique()),
            "class_counts": {
                str(k): int(v)
                for k, v in sorted(Counter(cdf["diagnosis"].astype(int).tolist()).items())
            },
        }

    overlaps = {}
    if len(clean_sha_sets) == 3 and all(clean_sha_sets.values()):
        overlaps = {
            "train_validation": len(clean_sha_sets["train"] & clean_sha_sets["validation"]),
            "train_test": len(clean_sha_sets["train"] & clean_sha_sets["test"]),
            "validation_test": len(clean_sha_sets["validation"] & clean_sha_sets["test"]),
        }

    report: dict[str, Any] = {
        "raw_record_count": len(raw_records),
        "unique_file_sha256_count": len(by_sha),
        "unique_rgb_sha256_count": len({r["rgb_sha256"] for r in raw_records}),
        "duplicate_sha256_groups": len(duplicate_groups),
        "conflicting_label_groups": len(conflicting_groups),
        "cross_split_duplicate_pairs": cs_pairs,
        "within_train_duplicate_groups": wt_groups,
        "within_train_excess_copies": wt_excess,
        "cross_split_conflicting_pairs": cs_conf_pairs,
        "within_train_conflicting_pairs": wt_conf_pairs,
        "clean_splits": clean_summary,
        "clean_cross_split_sha256_overlaps": overlaps,
    }
    out_dir = project_root / "outputs" / "EXP01"
    if raw_records:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "integrity_audit.json").write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
    return report


__all__ = [
    "audit_raw_and_clean_splits",
    "compute_file_sha256",
    "compute_rgb_pixel_sha256",
    "index_raw_pngs",
]
