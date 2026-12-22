"""Regression tests for clean deduplicated APTOS 2019 splits and SHA-256 isolation."""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_integrity.deduplication import compute_file_sha256, index_raw_pngs


class CleanSplitsAndLeakageTests(unittest.TestCase):
    """Verify clean split manifests, counts, label ranges, and cross-split disjointness."""

    def test_clean_split_manifests_match_provenance_contract(self) -> None:
        splits_dir = PROJECT_ROOT / "dataset" / "splits"
        prov_path = splits_dir / "split_provenance.json"
        self.assertTrue(prov_path.is_file())
        prov = json.loads(prov_path.read_text(encoding="utf-8"))

        self.assertEqual(prov["raw_total"], 3662)
        self.assertEqual(prov["clean_total"], 3504)
        self.assertEqual(prov["purged_total"], 158)
        self.assertEqual(
            prov["cross_split_sha256_overlaps"],
            {"train_validation": 0, "train_test": 0, "validation_test": 0},
        )

        expected_counts = {"train": 2804, "validation": 361, "test": 339}
        sha_re = re.compile(r"^[0-9a-f]{64}$")
        seen_ids: set[str] = set()
        seen_shas: set[str] = set()
        for split_name, filename in [
            ("train", "train_ids.csv"),
            ("validation", "validation_ids.csv"),
            ("test", "test_ids.csv"),
        ]:
            csv_path = splits_dir / filename
            self.assertTrue(csv_path.is_file())
            df = pd.read_csv(csv_path)
            self.assertEqual(list(df.columns), ["id_code", "diagnosis", "sha256"])
            self.assertEqual(len(df), expected_counts[split_name])
            self.assertFalse(df.isna().any().any())
            self.assertEqual(df["id_code"].nunique(), len(df))
            self.assertEqual(df["sha256"].nunique(), len(df))
            self.assertTrue(all(bool(sha_re.match(s)) for s in df["sha256"].astype(str)))
            self.assertTrue(set(df["diagnosis"].unique()).issubset({0, 1, 2, 3, 4}))

            overlap = seen_ids & set(df["id_code"].astype(str))
            self.assertEqual(len(overlap), 0)
            seen_ids.update(df["id_code"].astype(str))

            sha_overlap = seen_shas & set(df["sha256"].astype(str))
            self.assertEqual(len(sha_overlap), 0)
            seen_shas.update(df["sha256"].astype(str))

            dist = {
                str(k): int(v)
                for k, v in sorted(df["diagnosis"].value_counts().to_dict().items())
            }
            self.assertEqual(dist, prov["splits"][split_name]["class_distribution"])

    def test_clean_test_has_zero_sha256_overlap_with_raw_train_and_val(self) -> None:
        raw_dir = PROJECT_ROOT / "dataset" / "raw"
        if not (raw_dir / "train.csv").is_file():
            self.skipTest("Raw APTOS 2019 images are not present in this checkout.")

        png_map = index_raw_pngs(raw_dir)
        if not png_map:
            self.skipTest("Raw PNG files are not present in this checkout.")

        raw_train_ids = pd.read_csv(raw_dir / "train.csv")["id_code"].astype(str).tolist()
        raw_val_ids = pd.read_csv(raw_dir / "valid.csv")["id_code"].astype(str).tolist()
        clean_test_df = pd.read_csv(PROJECT_ROOT / "dataset/splits/test_ids.csv")
        clean_test_ids = clean_test_df["id_code"].astype(str).tolist()

        raw_train_val_shas = {
            compute_file_sha256(png_map[i]) for i in (raw_train_ids + raw_val_ids)
        }
        clean_test_shas = {compute_file_sha256(png_map[i]) for i in clean_test_ids}
        self.assertEqual(clean_test_shas, set(clean_test_df["sha256"].astype(str)))
        self.assertEqual(len(clean_test_shas), 339)
        self.assertEqual(len(clean_test_shas & raw_train_val_shas), 0)


if __name__ == "__main__":
    unittest.main()
