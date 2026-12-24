
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "sms_cleaned.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "splits"

TEST_SIZE = 0.20
RANDOM_STATE = 42


def main():
    df = pd.read_csv(INPUT_PATH)

    X = df["message"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    train_df = pd.DataFrame({
        "label": y_train,
        "message": X_train
    })

    test_df = pd.DataFrame({
        "label": y_test,
        "message": X_test
    })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False,
        encoding="utf-8"
    )

    test_df.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False,
        encoding="utf-8"
    )

    print("\n========== SPLIT SUMMARY ==========")
    print(f"Total records: {len(df)}")
    print(f"Training records: {len(train_df)}")
    print(f"Testing records: {len(test_df)}")

    print("\n========== TRAINING DISTRIBUTION ==========")
    print(train_df["label"].value_counts())
    print(
        (train_df["label"].value_counts(normalize=True) * 100).round(2)
    )

    print("\n========== TESTING DISTRIBUTION ==========")
    print(test_df["label"].value_counts())
    print(
        (test_df["label"].value_counts(normalize=True) * 100).round(2)
    )

    print("\n========== SPLIT COMPLETED ==========")
    print(f"Files saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
