from pathlib import Path
import pandas as pd


def dataset_statistics(dataset_path: Path) -> None:
    """
    Display basic statistics of the dataset.
    """

    csv_path = dataset_path / "raw" / "train.csv"

    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)

    if not csv_path.exists():
        print("[MISSING] train.csv not found.")
        return

    train_df = pd.read_csv(csv_path)

    print(f"Total Images : {len(train_df)}")
    print(f"Columns      : {list(train_df.columns)}")

    print("\nClass Distribution")
    print(train_df["diagnosis"].value_counts().sort_index())