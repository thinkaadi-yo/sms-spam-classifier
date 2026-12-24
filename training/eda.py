
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "sms_cleaned.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"


def load_cleaned_data():
    df = pd.read_csv(DATA_PATH)

    # Character count for each message
    df["message_length"] = df["message"].str.len()

    return df


def plot_class_distribution(df):
    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="label",
        hue="label",
        palette="Set2",
        legend=False
    )

    plt.title("SMS Class Distribution")
    plt.xlabel("Message Class")
    plt.ylabel("Number of Messages")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "class_distribution.png")
    plt.close()


def plot_message_lengths(df):
    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="message_length",
        hue="label",
        bins=40,
        kde=True,
        element="step"
    )

    plt.title("SMS Message Length Distribution")
    plt.xlabel("Message Length (Characters)")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "message_length_distribution.png")
    plt.close()


def plot_length_comparison(df):
    plt.figure(figsize=(7, 5))

    sns.boxplot(
        data=df,
        x="label",
        y="message_length",
        hue="label",
        palette="Set2",
        legend=False
    )

    plt.title("Message Length by Class")
    plt.xlabel("Message Class")
    plt.ylabel("Message Length (Characters)")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "message_length_boxplot.png")
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_cleaned_data()

    print("\n========== MESSAGE LENGTH BY CLASS ==========")
    print(
        df.groupby("label")["message_length"]
        .describe()
        .round(2)
    )

    plot_class_distribution(df)
    plot_message_lengths(df)
    plot_length_comparison(df)

    print("\nEDA completed successfully.")
    print(f"Charts saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
