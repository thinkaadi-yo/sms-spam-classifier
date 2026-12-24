
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    precision_recall_curve,
    classification_report,
    f1_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from training.train import load_training_data, build_models
from training.config import RANDOM_STATE, CV_FOLDS


def main():
    X, y = load_training_data()

    pipelines = build_models()
    model = pipelines["LinearSVC"]

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    print("Generating out-of-fold decision scores...")

    scores = cross_val_predict(
        clone(model),
        X,
        y,
        cv=cv,
        method="decision_function",
        n_jobs=-1
    )

    precision, recall, thresholds = precision_recall_curve(
        y,
        scores,
        pos_label="spam"
    )

    # The final precision and recall entries have no corresponding threshold.
    precision = precision[:-1]
    recall = recall[:-1]

    f1_scores = (
        2 * precision * recall /
        (precision + recall + 1e-10)
    )

    best_index = np.argmax(f1_scores)

    best_threshold = thresholds[best_index]

    print("\n========== BEST F1 THRESHOLD ==========")
    print(f"Threshold: {best_threshold:.4f}")
    print(f"Precision: {precision[best_index]:.4f}")
    print(f"Recall:    {recall[best_index]:.4f}")
    print(f"F1-score:  {f1_scores[best_index]:.4f}")

    print("\n========== DEFAULT THRESHOLD ==========")

    default_predictions = np.where(
        scores >= 0,
        "spam",
        "ham"
    )

    print(
        classification_report(
            y,
            default_predictions,
            labels=["ham", "spam"],
            zero_division=0
        )
    )

    print("\n========== SELECTED THRESHOLDS ==========")

    candidates = []

    for threshold in [0.0, best_threshold]:
        predictions = np.where(
            scores >= threshold,
            "spam",
            "ham"
        )

        candidates.append({
            "threshold": threshold,
            "precision": np.mean(
                (predictions == "spam") & (y == "spam")
            ) / max(np.mean(predictions == "spam"), 1e-10),
            "recall": np.mean(
                (predictions == "spam") & (y == "spam")
            ) / np.mean(y == "spam"),
            "f1": f1_score(
                y,
                predictions,
                pos_label="spam"
            )
        })

    print(pd.DataFrame(candidates).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
