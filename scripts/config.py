"""Shared paths and constants for the predictive maintenance ML pipeline."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_FILE = DATA_DIR / "engine_data.csv"
TRAIN_DATA_FILE = ARTIFACTS_DIR / "train.csv"
TEST_DATA_FILE = ARTIFACTS_DIR / "test.csv"
BEST_MODEL_FILE = MODELS_DIR / "best_model.joblib"
EXPERIMENT_LOG_FILE = ARTIFACTS_DIR / "experiment_log.json"
GRID_SEARCH_LOG_FILE = ARTIFACTS_DIR / "grid_search_log.csv"
VALIDATION_SUMMARY_FILE = ARTIFACTS_DIR / "validation_summary.txt"

TARGET_COLUMN = "Engine Condition"
FEATURE_COLUMNS = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
]

EXPECTED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]
RANDOM_STATE = 42
TEST_SIZE = 0.2
