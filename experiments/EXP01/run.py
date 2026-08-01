"""
Experiment 01
Dataset Integrity Verification
"""

from pathlib import Path
import sys

# -------------------------------------------------------
# Add project root to Python path
# -------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# -------------------------------------------------------

from src.dataset_integrity.verify_dataset import verify_dataset


def main():

    print("=" * 70)
    print("DR Research Framework")
    print("Experiment 01 : Dataset Integrity Verification")
    print("=" * 70)

    verify_dataset(PROJECT_ROOT)

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()