
from pathlib import Path

import joblib


# Locate the project root independently of the terminal's working directory.
from api.app.config import MODEL_PATH


class SpamPredictor:
    """Loads the trained model and performs SMS classification."""

    def __init__(self, model_path: Path = MODEL_PATH):
        self.model_path = model_path
        self.pipeline = None
        self.threshold = None
        self.model_name = None

    def load(self):
        """Load the saved model artifact into memory."""

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {self.model_path}"
            )

        artifact = joblib.load(self.model_path)

        self.pipeline = artifact["pipeline"]
        self.threshold = float(artifact["decision_threshold"])
        self.model_name = artifact["model_name"]

        print(f"Model loaded: {self.model_name}")
        print(f"Decision threshold: {self.threshold}")

    def predict(self, message: str):
        """Classify one SMS message."""

        if self.pipeline is None:
            raise RuntimeError("Model has not been loaded.")

        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message cannot be empty.")

        # LinearSVC returns a decision score, not a probability.
        score = float(
            self.pipeline.decision_function([message])[0]
        )

        prediction = (
            "spam" if score >= self.threshold else "ham"
        )

        return {
            "prediction": prediction,
            "is_spam": prediction == "spam",
            "decision_score": score,
        }
