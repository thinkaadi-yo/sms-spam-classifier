
from pathlib import Path

import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "SMSSpamCollection"


def load_dataset() -> pd.DataFrame:
    """Load the raw SMS dataset without modifying its contents."""

    records = []

    with DATA_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            label, separator, message = line.rstrip("\n\r").partition("\t")

            if not separator:
                raise ValueError(
                    f"Missing tab separator at line {line_number}"
                )

            records.append({
                "label": label,
                "message": message
            })

    return pd.DataFrame(records)


def inspect_dataset(df: pd.DataFrame) -> None:
    """Display basic dataset quality and distribution statistics."""

    print("\n========== DATASET OVERVIEW ==========")
    print(f"Total records: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    print("\n========== LABEL DISTRIBUTION ==========")
    print(df["label"].value_counts())

    print("\n========== LABEL PERCENTAGES ==========")
    print((df["label"].value_counts(normalize=True) * 100).round(2))

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    print("\n========== EMPTY MESSAGES ==========")
    print((df["message"].str.strip() == "").sum())

    print("\n========== DUPLICATE RECORDS ==========")
    print(df.duplicated().sum())

    print("\n========== MESSAGE LENGTH ==========")
    message_lengths = df["message"].str.len()

    print(message_lengths.describe())

    print("\n========== SAMPLE RECORDS ==========")
    print(df.head())


def main():
    df = load_dataset()
    inspect_dataset(df)


if __name__ == "__main__":
    main()
