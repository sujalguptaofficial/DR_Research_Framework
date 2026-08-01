from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split


def create_train_test_split(
    csv_path: Path,
    output_dir: Path,
    test_size: float = 0.10,
    random_state: int = 42,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    print("\nCreating stratified train/test split...")


    # Load metadata
    df = pd.read_csv(csv_path)


    # Check required columns
    required_columns = [
        "id_code",
        "diagnosis",
    ]

    for col in required_columns:

        if col not in df.columns:
            raise ValueError(
                f"Missing column: {col}"
            )


    print(
        f"Total images: {len(df)}"
    )


    # Stratified split
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["diagnosis"],
        random_state=random_state,
    )


    print(
        f"Training images: {len(train_df)}"
    )

    print(
        f"Test images: {len(test_df)}"
    )


    # Save splits

    train_df.to_csv(
        output_dir / "train_split.csv",
        index=False,
    )


    test_df.to_csv(
        output_dir / "test_split.csv",
        index=False,
    )


    print("\nSplit completed successfully.")

    print(
        "Test set is locked and should not be modified."
    )