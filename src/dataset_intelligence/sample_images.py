from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


def sample_images(dataset_path: Path, output_dir: Path) -> None:
    """
    Generate a figure containing one sample image from each DR class.
    """

    csv_path = dataset_path / "raw" / "train.csv"
    image_dir = dataset_path / "raw" / "train_images"

    if not csv_path.exists():
        print("[MISSING] train.csv not found.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))

    for grade in range(5):

        row = df[df["diagnosis"] == grade].iloc[0]

        image_path = image_dir / f"{row['id_code']}.png"

        image = Image.open(image_path)

        axes[grade].imshow(image)
        axes[grade].set_title(f"Grade {grade}")
        axes[grade].axis("off")

    plt.tight_layout()

    save_path = output_dir / "sample_images.png"

    plt.savefig(save_path, dpi=300)

    plt.close()

    print(f"[OK] Saved: {save_path}")