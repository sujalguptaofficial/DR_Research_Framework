from pathlib import Path

import numpy as np
from PIL import Image


def image_quality(dataset_path: Path) -> None:
    """
    Compute dataset brightness statistics.
    """

    image_dir = dataset_path / "raw" / "train_images"

    print("\n" + "=" * 60)
    print("IMAGE QUALITY")
    print("=" * 60)

    image_files = sorted(image_dir.glob("*.png"))

    brightness = []

    from tqdm import tqdm
    for image_path in tqdm(image_files, desc="Analysing Images"): 

        image = Image.open(image_path).convert("L")

        brightness.append(np.array(image).mean())

    brightness = np.array(brightness)

    print(f"Images Analysed : {len(brightness)}")
    print(f"Mean Brightness : {brightness.mean():.2f}")
    print(f"Std Brightness  : {brightness.std():.2f}")
    print(f"Minimum         : {brightness.min():.2f}")
    print(f"Maximum         : {brightness.max():.2f}")
    