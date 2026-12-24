
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

from training.config import (
    TRAIN_DATA_PATH,
    TFIDF_CONFIG,
    RANDOM_STATE,
    CV_FOLDS,
    REPORT_DIR,
)


def load_training_data():
    """Load only the training dataset."""

    df = pd.read_csv(TRAIN_DATA_PATH)

    X = df["message"]
    y = df["label"]

    return X, y


def build_models():
    """Create three TF-IDF + classifier pipelines."""

    models = {
        "MultinomialNB": MultinomialNB(),

        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),

        "LinearSVC": LinearSVC(
            random_state=RANDOM_STATE
        ),
    }

    pipelines = {}

    for name, classifier in models.items():

        pipeline = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(**TFIDF_CONFIG)
            ),
            (
                "classifier",
                classifier
            )
        ])

        pipelines[name] = pipeline

    return pipelines


def evaluate_models(X, y, pipelines):
    """Evaluate models using stratified cross-validation."""

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "precision": make_scorer(
            precision_score,
            pos_label="spam",
            zero_division=0
        ),
        "recall": make_scorer(
            recall_score,
            pos_label="spam",
            zero_division=0
        ),
        "f1": make_scorer(
            f1_score,
            pos_label="spam",
            zero_division=0
        ),
    }

    results = []

    for name, pipeline in pipelines.items():

        print(f"\nEvaluating: {name}")

        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        result = {
            "model": name,
            "precision_mean": scores["test_precision"].mean(),
            "precision_std": scores["test_precision"].std(),
            "recall_mean": scores["test_recall"].mean(),
            "recall_std": scores["test_recall"].std(),
            "f1_mean": scores["test_f1"].mean(),
            "f1_std": scores["test_f1"].std(),
        }

        results.append(result)

        print(f"Precision: {result['precision_mean']:.4f}")
        print(f"Recall:    {result['recall_mean']:.4f}")
        print(f"F1-score:  {result['f1_mean']:.4f}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="f1_mean",
        ascending=False
    )

    return results_df


def main():
    print("========== LOADING TRAINING DATA ==========")

    X, y = load_training_data()

    print(f"Training samples: {len(X)}")
    print(f"Features: Raw SMS text")
    print(f"Cross-validation folds: {CV_FOLDS}")

    pipelines = build_models()

    results = evaluate_models(
        X,
        y,
        pipelines
    )

    print("\n========== MODEL COMPARISON ==========")

    print(
        results.round(4).to_string(index=False)
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "cv_results.csv"

    results.to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
