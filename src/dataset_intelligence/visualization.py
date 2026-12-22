from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def class_distribution_plot(dataset_path: Path, output_dir: Path) -> None:
    """
    Generate a bar chart of class distribution.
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

    plt.figure(figsize=(8, 5))

    distribution.plot(kind="bar")

    plt.title("APTOS 2019 Class Distribution")
    plt.xlabel("Diabetic Retinopathy Grade")
    plt.ylabel("Number of Images")

    plt.tight_layout()

    save_path = output_dir / "class_distribution.png"

    plt.savefig(save_path, dpi=300)

    plt.close()

    print(f"[OK] Saved: {save_path}")