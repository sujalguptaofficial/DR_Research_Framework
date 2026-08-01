from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]


if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


from src.preprocessing.pipeline import preprocessing_pipeline



def main():

    print("=" * 70)
    print("DR Research Framework")
    print("Experiment 03 : Image Preprocessing")
    print("=" * 70)


    preprocessing_pipeline(
        PROJECT_ROOT
    )


    print("\nExperiment completed.")



if __name__ == "__main__":
    main()