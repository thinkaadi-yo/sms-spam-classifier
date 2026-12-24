
from pathlib import Path


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
SPLIT_DIR = DATA_DIR / "splits"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"


# Dataset paths
TRAIN_DATA_PATH = SPLIT_DIR / "train.csv"
TEST_DATA_PATH = SPLIT_DIR / "test.csv"


# Model artifact directory
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# Experiment configuration
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


# Text feature configuration
TFIDF_CONFIG = {
    "lowercase": True,
    "strip_accents": "unicode",
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
}


# Target labels
LABELS = ["ham", "spam"]
