from pathlib import Path
import pandas as pd


def dataset_profile(dataset_path: Path) -> None:
    """
    Print basic information about the dataset.
    """

    csv_path = dataset_path / "raw" / "train.csv"

    print("\n" + "=" * 60)
    print("DATASET PROFILE")
    print("=" * 60)

    if not csv_path.exists():
        print("[MISSING] train.csv not found.")
        return

    df = pd.read_csv(csv_path)

    print(f"Total Samples : {len(df)}")
    print(f"Total Columns : {len(df.columns)}")
    print(f"Column Names  : {list(df.columns)}")
    print(f"Missing Values: {df.isnull().sum().sum()}")
    print(f"Duplicate Rows: {df.duplicated().sum()}")