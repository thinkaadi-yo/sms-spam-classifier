import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from training.train import load_training_data, build_models
from training.config import TEST_DATA_PATH, MODEL_DIR


# Threshold selected using training out-of-fold predictions.
DECISION_THRESHOLD = -0.1114


def load_test_data():
    """Load the untouched test dataset."""
    df = pd.read_csv(TEST_DATA_PATH)

    X = df["message"].astype(str)
    y = df["label"].astype(str)

    return X, y


def evaluate_predictions(y_true, predictions, threshold_name):
    """Print classification metrics and confusion matrix."""

    print(f"\n========== {threshold_name} ==========")

    print(
        classification_report(
            y_true,
            predictions,
            labels=["ham", "spam"],
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=["ham", "spam"]
    )

    print("Confusion Matrix:")
    print("Rows = Actual | Columns = Predicted")
    print(matrix)

    print("\nSpam-specific metrics:")
    print(
        f"Precision: {precision_score(y_true, predictions, pos_label='spam'):.4f}")
    print(
        f"Recall:    {recall_score(y_true, predictions, pos_label='spam'):.4f}")
    print(f"F1-score:  {f1_score(y_true, predictions, pos_label='spam'):.4f}")
    print(f"Accuracy:  {accuracy_score(y_true, predictions):.4f}")


def main():

    print("Loading training data...")
    X_train, y_train = load_training_data()

    print("Loading test data...")
    X_test, y_test = load_test_data()

    print("\nBuilding LinearSVC pipeline...")
    models = build_models()
    model = models["LinearSVC"]

    print("Training on the complete training dataset...")
    model.fit(X_train, y_train)

    print("Generating test decision scores...")
    scores = model.decision_function(X_test)

    # Default LinearSVC decision boundary.
    default_predictions = [
        "spam" if score >= 0 else "ham"
        for score in scores
    ]

    # Previously selected threshold.
    tuned_predictions = [
        "spam" if score >= DECISION_THRESHOLD else "ham"
        for score in scores
    ]

    evaluate_predictions(
        y_test,
        default_predictions,
        "TEST RESULTS — DEFAULT THRESHOLD (0.0)"
    )

    evaluate_predictions(
        y_test,
        tuned_predictions,
        f"TEST RESULTS — TUNED THRESHOLD ({DECISION_THRESHOLD})"
    )

    # Save both the fitted pipeline and its decision threshold.
    artifact = {
        "pipeline": model,
        "decision_threshold": 0.0,
        "model_name": "LinearSVC",
        "labels": ["ham", "spam"],
    }

    model_path = MODEL_DIR / "linear_svc_pipeline.joblib"
    joblib.dump(artifact, model_path)

    print("\n========== MODEL SAVED ==========")
    print(f"Path: {model_path}")
    print("Model: LinearSVC")
    print("Deployment decision threshold: 0.0")


if __name__ == "__main__":
    main()
