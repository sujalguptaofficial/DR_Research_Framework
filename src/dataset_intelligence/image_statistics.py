from pathlib import Path
from PIL import Image


def image_statistics(dataset_path: Path) -> None:
    """
    Compute basic image statistics.
    """

    image_dir = dataset_path / "raw" / "train_images"

    print("\n" + "=" * 60)
    print("IMAGE STATISTICS")
    print("=" * 60)

    if not image_dir.exists():
        print("[MISSING] train_images folder not found.")
        return

    image_files = sorted(image_dir.glob("*.png"))

    if len(image_files) == 0:
        print("[MISSING] No PNG images found.")
        return

    widths = []
    heights = []

    for image_path in image_files:
        with Image.open(image_path) as img:
            width, height = img.size
            widths.append(width)
            heights.append(height)

    print(f"Total Images : {len(image_files)}")
    print(f"Average Width  : {sum(widths) / len(widths):.2f}")
    print(f"Average Height : {sum(heights) / len(heights):.2f}")
    print(f"Minimum Width  : {min(widths)}")
    print(f"Maximum Width  : {max(widths)}")
    print(f"Minimum Height : {min(heights)}")
    print(f"Maximum Height : {max(heights)}")