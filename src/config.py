"""Project-wide constants, file paths, and constraint thresholds.

All modules read shared paths and lower-bound project constraints from this
central configuration module.
"""

import os
from pathlib import Path

# Prevent OpenMP library conflicts on macOS/Windows environments
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# --- Directory structure --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# --- Data source (UCI ML Repository, ID 296) ------------------------------
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
RAW_CSV_PATH = RAW_DATA_DIR / "diabetic_data.csv"
IDS_MAPPING_PATH = RAW_DATA_DIR / "IDS_mapping.csv"

# --- Column roles ---------------------------------------------------------
TARGET_RAW = "readmitted"          # Raw target: 'NO', '>30', '<30'
TARGET = "readmitted_30d"          # Binary target: 1 = '<30', 0 = others
POSITIVE_LABEL = "<30"
ID_COLUMNS = ["encounter_id", "patient_nbr"]

# Columns stored as integers that represent nominal categorical ID codes.
NOMINAL_CODE_COLUMNS = [
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
]

# Missing values are encoded as '?' in the raw CSV.
# NOTE: 'None' in A1Cresult and max_glu_serum is NOT missing data; it is a
# valid clinical category meaning "test not performed".
NA_VALUES = ["?"]

# --- Mandatory project lower-bound constraints ----------------------------
MIN_ROWS = 20_000
MIN_FEATURES = 20
MIN_CATEGORICAL_RATIO = 0.30
MIN_IMBALANCE_RATIO = 3.0          # majority / minority >= 3 (1:3)
MIN_MISSING_RATIO = 0.05           # met in Phase 2 (including injection)

RANDOM_STATE = 42
