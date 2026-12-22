from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def class_distribution_pie(dataset_path: Path, output_dir: Path) -> None:
    """
    Generate a pie chart of class distribution.
    """

    csv_path = dataset_path / "raw" / "train.csv"

    if not csv_path.exists():
        print("[MISSING] train.csv not found.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    distribution = (
        df["diagnosis"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(7, 7))

    plt.pie(
        distribution,
        labels=distribution.index,
        autopct="%1.1f%%",
        startangle=90,
    )

    plt.title("APTOS 2019 Class Distribution")

    plt.tight_layout()

    save_path = output_dir / "class_distribution_pie.png"

    plt.savefig(save_path, dpi=300)

    plt.close()

    print(f"[OK] Saved: {save_path}")