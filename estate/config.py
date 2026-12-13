"""Central configuration: paths, schema and category lists.

All paths are derived from this file's location, so the project works no matter
where it is placed or which directory the scripts are started from.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
FIG_DIR = ARTIFACT_DIR / "figures"
METRICS_DIR = ARTIFACT_DIR / "metrics"
PROCESSED_DIR = ARTIFACT_DIR / "data"

# To use REAL data: put a CSV with the columns in RAW_COLUMNS at this path
# (or set the environment variable LAHORE_DATA_CSV). It is picked up automatically.
REAL_DATASET_PATH = Path(os.environ.get("LAHORE_DATA_CSV", DATA_DIR / "lahore_houses.csv"))
SYNTHETIC_DATASET_PATH = DATA_DIR / "lahore_houses_SYNTHETIC.csv"

CLEANED_PATH = PROCESSED_DIR / "cleaned_data.csv"
PREDICTIONS_PATH = METRICS_DIR / "test_predictions.csv"
METRICS_PATH = METRICS_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2

MARLA_SQFT = 272.25   # 1 Marla = 272.25 sq ft
KANAL_IN_MARLA = 20   # 1 Kanal = 20 Marla

SOCIETIES = [
    "DHA Lahore", "Bahria Town", "Johar Town", "Model Town", "Gulberg",
    "Wapda Town", "Askari", "Valencia Town", "Lake City", "Faisal Town",
    "Garden Town", "Iqbal Town", "Township", "LDA Avenue",
]
PROPERTY_TYPES = ["House", "Upper Portion", "Lower Portion", "Villa"]
CONDITIONS = ["Poor", "Average", "Good", "Excellent"]          # ordered
FURNISHING = ["Unfurnished", "Semi-Furnished", "Furnished"]     # ordered
AREA_UNITS = ["Marla", "Kanal"]

TARGET = "price_pkr"
BINARY_RAW = ["garage", "servant_quarter", "electricity", "gas"]
RAW_COLUMNS = [
    "society", "property_type", "area_value", "area_unit", "covered_area_sqft",
    "bedrooms", "bathrooms", "floors", "house_age", "condition", "furnishing",
    "garage", "servant_quarter", "electricity", "gas", TARGET,
]

# Model input features (after unit standardisation + feature engineering)
NUMERIC_FEATURES = [
    "area_marla", "log_area_marla", "covered_area_sqft", "log_covered_area",
    "bedrooms", "bathrooms", "floors", "house_age",
    "coverage_ratio", "bath_per_bed", "amenity_score",
]
ORDINAL_FEATURES = ["condition", "furnishing"]
NOMINAL_FEATURES = ["society", "property_type"]
BINARY_FEATURES = BINARY_RAW
MODEL_FEATURES = NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES + BINARY_FEATURES

MODEL_KEYS = ["decision_tree", "linear_regression", "random_forest"]
MODEL_NAMES = {
    "decision_tree": "Decision Tree Regressor",
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest Regressor",
}


def ensure_dirs() -> None:
    for d in (DATA_DIR, MODEL_DIR, FIG_DIR, METRICS_DIR, PROCESSED_DIR):
        d.mkdir(parents=True, exist_ok=True)
