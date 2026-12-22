"""Step 01: Verify raw APTOS 2019 SHA-256 integrity and clean split disjointness."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_integrity.deduplication import audit_raw_and_clean_splits


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify SHA-256 byte and pixel integrity across APTOS 2019 splits."
    )
    parser.add_argument(
        "--verify-rgb-pixels",
        action="store_true",
        help="Also hash decoded RGB uint8 pixel buffers to screen for re-encoded PNGs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write split_integrity_report.json.",
    )
    args = parser.parse_args()

    report = audit_raw_and_clean_splits(ROOT, verify_rgb_pixels=args.verify_rgb_pixels)
    payload = json.dumps(report, indent=2)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "split_integrity_report.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)
    overlaps = report.get("clean_cross_split_sha256_overlaps", {})
    if any(count != 0 for count in overlaps.values()):
        print("ERROR: Non-zero SHA-256 overlap detected across clean splits.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
