
from training.inspect_data import load_dataset


def analyze_duplicates(df):
    print("\n========== DUPLICATE ANALYSIS ==========")

    # Count unique messages
    print(f"Total records: {len(df)}")
    print(f"Unique message texts: {df['message'].nunique()}")

    # Messages appearing more than once
    duplicate_mask = df.duplicated(subset="message", keep=False)
    duplicate_groups = df[duplicate_mask].groupby("message")

    print(f"Messages appearing multiple times: {len(duplicate_groups)}")

    # Check whether repeated messages have conflicting labels
    label_counts = duplicate_groups["label"].nunique()
    conflicting_messages = label_counts[label_counts > 1]

    print(
        "Messages with conflicting labels:",
        len(conflicting_messages)
    )

    # Count duplicate records within the same label
    print(
        "Duplicate rows (including repeated occurrences):",
        df.duplicated(subset=["label", "message"]).sum()
    )

    # Display a few conflicting examples, if any
    if len(conflicting_messages) > 0:
        print("\n========== CONFLICTING EXAMPLES ==========")

        for message in conflicting_messages.index[:5]:
            print("\nMessage:", message)
            print(
                df[df["message"] == message][["label", "message"]]
            )

    else:
        print("\nNo conflicting labels found.")


if __name__ == "__main__":
    dataset = load_dataset()
    analyze_duplicates(dataset)
