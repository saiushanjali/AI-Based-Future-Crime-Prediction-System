import os
from pathlib import Path

# Base Paths
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Ensure directories exist
for directory in [DATASET_DIR, MODELS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# File Paths
RAW_CRIMES_08_11 = DATASET_DIR / "Chicago_Crimes_2008_to_2011.csv"
RAW_CRIMES_12_17 = DATASET_DIR / "Chicago_Crimes_2012_to_2017.csv"
RAW_CRIMES_24_26 = DATASET_DIR / "Chicago_Crimes_2024_to_2026.csv"
MERGED_CRIME_DATA = DATASET_DIR / "crime_data.csv"
PREPROCESSED_CRIME_DATA = DATASET_DIR / "preprocessed_crime_data.csv"

# Model Paths
XGB_MODEL_PATH = MODELS_DIR / "xgb_model.pkl"
KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_model.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
RISK_METADATA_PATH = MODELS_DIR / "risk_metadata.json"

# Column Configurations
REQUIRED_COLS = [
    "Date", "Primary Type", "District", "Ward", 
    "Arrest", "Domestic", "Latitude", "Longitude"
]

FEATURE_COLS = [
    "District", "Ward", "Latitude", "Longitude", 
    "Year", "Month", "Day", "Hour", "Weekday", 
    "Arrest", "Domestic"
]

# Crime Severity Mapping (1 = Low, 2 = Medium, 3 = High, 4 = Extreme)
SEVERITY_MAPPING = {
    "HOMICIDE": 4,
    "KIDNAPPING": 4,
    "CRIMINAL SEXUAL ASSAULT": 4,
    "OFFENSE INVOLVING CHILDREN": 3,
    "ROBBERY": 3,
    "ASSUALT": 3,  # Include spelling variation
    "ASSAULT": 3,
    "BATTERY": 3,
    "ARSON": 3,
    "BURGLARY": 2,
    "THEFT": 2,
    "MOTOR VEHICLE THEFT": 2,
    "DECEPTIVE PRACTICE": 2,
    "WEAPONS VIOLATION": 3,
    "NARCOTIC": 2,  # Spelling variation
    "NARCOTICS": 2,
    "PROSTITUTION": 1,
    "GAMBLING": 1,
    "LIQUOR LAW VIOLATION": 1,
    "CRIMINAL DAMAGE": 2,
    "CRIMINAL TRESPASS": 2,
    "PUBLIC PEACE VIOLATION": 1,
    "INTERFERENCE WITH PUBLIC OFFICER": 1,
    "OTHER OFFENSE": 2
}

def get_severity_score(crime_type):
    """Returns severity score between 1 and 4. Defaults to 2 (Medium) if unknown."""
    if not isinstance(crime_type, str):
        return 2
    return SEVERITY_MAPPING.get(crime_type.upper(), 2)
