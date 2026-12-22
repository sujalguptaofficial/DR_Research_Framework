from pathlib import Path
import pandas as pd


def class_distribution(dataset_path: Path) -> None:
    """
    Display the distribution of diabetic retinopathy classes.
    """

    csv_path = dataset_path / "raw" / "train.csv"

    print("\n" + "=" * 60)
    print("CLASS DISTRIBUTION")
    print("=" * 60)

    if not csv_path.exists():
        print("[MISSING] train.csv not found.")
        return

    df = pd.read_csv(csv_path)

    distribution = (
        df["diagnosis"]
        .value_counts()
        .sort_index()
    )

    print(distribution)

    print("\nPercentage Distribution")

    percentage = (
        distribution / len(df) * 100
    ).round(2)

    print(percentage)