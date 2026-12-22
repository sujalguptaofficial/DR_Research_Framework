from pathlib import Path

def check_raw_folder(dataset_path: Path) -> bool:
    """
    Check whether the raw dataset folder exists.
    """
    raw_folder = dataset_path / "raw"

    if raw_folder.exists():
        print("[OK] dataset/raw found.")
        return True

    print("[MISSING] dataset/raw not found.")
    return False


def check_train_csv(dataset_path: Path) -> bool:
    """
    Check whether train.csv exists.
    """
    train_csv = dataset_path / "raw" / "train.csv"

    if train_csv.exists():
        print("[OK] train.csv found.")
        return True

    print("[MISSING] train.csv not found.")
    return False


def check_train_images(dataset_path: Path) -> bool:
    """
    Check whether train_images folder exists.
    """
    folder = dataset_path / "raw" / "train_images"

    if folder.exists():
        print("[OK] train_images folder found.")
        return True

    print("[MISSING] train_images folder not found.")
    return False


def check_valid_csv(dataset_path: Path) -> bool:
    """
    Check whether valid.csv exists.
    """
    valid_csv = dataset_path / "raw" / "valid.csv"

    if valid_csv.exists():
        print("[OK] valid.csv found.")
        return True

    print("[MISSING] valid.csv not found.")
    return False


def check_test_csv(dataset_path: Path) -> bool:
    """
    Check whether test.csv exists.
    """
    test_csv = dataset_path / "raw" / "test.csv"

    if test_csv.exists():
        print("[OK] test.csv found.")
        return True

    print("[MISSING] test.csv not found.")
    return False


def check_valid_images(dataset_path: Path) -> bool:
    """
    Check whether val_images folder exists.
    """
    folder = dataset_path / "raw" / "val_images"

    if folder.exists():
        print("[OK] val_images folder found.")
        return True

    print("[MISSING] val_images folder not found.")
    return False


def check_test_images(dataset_path: Path) -> bool:
    """
    Check whether test_images folder exists.
    """
    folder = dataset_path / "raw" / "test_images"

    if folder.exists():
        print("[OK] test_images folder found.")
        return True

    print("[MISSING] test_images folder not found.")
    return False