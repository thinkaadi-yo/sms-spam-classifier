
from pathlib import Path

import pandas as pd

from training.inspect_data import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "sms_cleaned.csv"

VALID_LABELS = {"ham", "spam"}


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and remove exact duplicate records."""

    print("\n========== DATA VALIDATION ==========")

    # Validate labels
    invalid_labels = set(df["label"].unique()) - VALID_LABELS

    if invalid_labels:
        raise ValueError(f"Invalid labels found: {invalid_labels}")

    # Check missing values
    if df.isnull().any().any():
        raise ValueError("Missing values detected in dataset.")

    # Remove exact duplicate records
    original_count = len(df)

    cleaned_df = df.drop_duplicates(
        subset=["label", "message"],
        keep="first"
    ).copy()

    removed_count = original_count - len(cleaned_df)

    print(f"Original records: {original_count}")
    print(f"Removed duplicates: {removed_count}")
    print(f"Remaining records: {len(cleaned_df)}")

    return cleaned_df


def main():
    df = load_dataset()

    cleaned_df = prepare_dataset(df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    cleaned_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )

    print(f"\nCleaned dataset saved to: {OUTPUT_PATH}")

    print("\n========== CLEANED LABEL DISTRIBUTION ==========")
    print(cleaned_df["label"].value_counts())


if __name__ == "__main__":
    main()
