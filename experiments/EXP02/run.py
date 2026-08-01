from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.dataset_intelligence.run_analysis import run_analysis


def main():

    print("=" * 70)
    print("DR Research Framework")
    print("Experiment 02 : Dataset Intelligence")
    print("=" * 70)

    run_analysis(PROJECT_ROOT)

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()