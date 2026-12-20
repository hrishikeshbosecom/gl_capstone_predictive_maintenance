"""Central configuration for the predictive-maintenance pipeline.

Every script imports its paths, schema and constants from here, so a change
(new column, new cost ratio, new seed) is made in one place only.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DATA = DATA_DIR / "engine_data.csv"
DATA_CARD = DATA_DIR / "data_card.json"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"

MODELS_DIR = ROOT / "models"
MODEL_FILE = MODELS_DIR / "best_model.joblib"
METADATA_FILE = MODELS_DIR / "model_metadata.json"
METRICS_FILE = MODELS_DIR / "metrics.json"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TUNING_LOG = REPORTS_DIR / "tuning_results.csv"
MODEL_COMPARISON = REPORTS_DIR / "model_comparison.csv"

MLRUNS_DIR = ROOT / "mlruns"
MLFLOW_TRACKING_URI = f"sqlite:///{MLRUNS_DIR / 'mlflow.db'}"
MLFLOW_ARTIFACT_URI = (MLRUNS_DIR / "artifacts").as_uri()
MLFLOW_EXPERIMENT = "engine-predictive-maintenance"

# ---------------------------------------------------------------- schema
# Raw column name -> expected pandas dtype kind ("i" integer, "f" float).
EXPECTED_SCHEMA = {
    "Engine rpm": "i",
    "Lub oil pressure": "f",
    "Fuel pressure": "f",
    "Coolant pressure": "f",
    "lub oil temp": "f",
    "Coolant temp": "f",
    "Engine Condition": "i",
}

# Raw names mix spaces and capitalisation; standardise to snake_case.
RENAME_MAP = {
    "Engine rpm": "engine_rpm",
    "Lub oil pressure": "lub_oil_pressure",
    "Fuel pressure": "fuel_pressure",
    "Coolant pressure": "coolant_pressure",
    "lub oil temp": "lub_oil_temp",
    "Coolant temp": "coolant_temp",
    "Engine Condition": "engine_condition",
}

TARGET = "engine_condition"          # 1 = needs maintenance / faulty, 0 = normal
FEATURES = [c for c in RENAME_MAP.values() if c != TARGET]

FEATURE_LABELS = {
    "engine_rpm": "Engine RPM (rev/min)",
    "lub_oil_pressure": "Lub oil pressure (bar)",
    "fuel_pressure": "Fuel pressure (bar)",
    "coolant_pressure": "Coolant pressure (bar)",
    "lub_oil_temp": "Lub oil temperature (°C)",
    "coolant_temp": "Coolant temperature (°C)",
}

# Physically plausible operating bounds. Rows outside them are treated as
# sensor faults and removed; ordinary statistical (IQR) outliers are KEPT,
# because in predictive maintenance extreme readings are often the signal.
PHYSICAL_BOUNDS = {
    "engine_rpm": (50, 3000),
    "lub_oil_pressure": (0.0, 10.0),
    "fuel_pressure": (0.0, 25.0),
    "coolant_pressure": (0.0, 10.0),
    "lub_oil_temp": (40.0, 150.0),
    "coolant_temp": (40.0, 150.0),
}

MIN_ROWS = 10_000

# ---------------------------------------------------------------- modelling
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
N_ITER = 15                 # random-search trials per algorithm
PRIMARY_METRIC = "roc_auc"  # model-selection metric (threshold independent)

# Decision-threshold policy: the operating point must catch at least this
# share of faulty engines (recall), and among thresholds that do, the one with
# the highest precision (fewest false alarms) is chosen. Tuned on
# out-of-fold training predictions, never on the test set.
TARGET_RECALL = 0.90

# Business cost of errors, in relative units, used for the cost analysis in
# the report. A missed failure (false negative) means a breakdown: tow, major
# repair, downtime, safety risk. A false alarm (false positive) means one
# unnecessary inspection. NOTE: with ~63% faulty engines and ROC-AUC ~0.70,
# the model only beats "inspect every engine" while FN cost / FP cost stays
# below the break-even ratio reported in metrics.json.
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0
