from pathlib import Path

def check_raw_folder(dataset_path: Path) -> bool:
    """
    Check whether the raw dataset folder exists.
    """
    raw_folder = dataset_path / "raw"

    if raw_folder.exists():
        print("✅ dataset/raw found.")
        return True

    print("❌ dataset/raw not found.")
    return False


def check_train_csv(dataset_path: Path) -> bool:
    """
    Check whether train.csv exists.
    """
    train_csv = dataset_path / "raw" / "train.csv"

    if train_csv.exists():
        print("✅ train.csv found.")
        return True

    print("❌ train.csv not found.")
    return False


def check_train_images(dataset_path: Path) -> bool:
    """
    Check whether train_images folder exists.
    """
    folder = dataset_path / "raw" / "train_images"

    if folder.exists():
        print("✅ train_images folder found.")
        return True

    print("❌ train_images folder not found.")
    return False


def check_valid_csv(dataset_path: Path) -> bool:
    """
    Check whether valid.csv exists.
    """
    valid_csv = dataset_path / "raw" / "valid.csv"

    if valid_csv.exists():
        print("✅ valid.csv found.")
        return True

    print("❌ valid.csv not found.")
    return False


def check_test_csv(dataset_path: Path) -> bool:
    """
    Check whether test.csv exists.
    """
    test_csv = dataset_path / "raw" / "test.csv"

    if test_csv.exists():
        print("✅ test.csv found.")
        return True

    print("❌ test.csv not found.")
    return False


def check_valid_images(dataset_path: Path) -> bool:
    """
    Check whether val_images folder exists.
    """
    folder = dataset_path / "raw" / "val_images"

    if folder.exists():
        print("✅ val_images folder found.")
        return True

    print("❌ val_images folder not found.")
    return False


def check_test_images(dataset_path: Path) -> bool:
    """
    Check whether test_images folder exists.
    """
    folder = dataset_path / "raw" / "test_images"

    if folder.exists():
        print("✅ test_images folder found.")
        return True

    print("❌ test_images folder not found.")
    return False