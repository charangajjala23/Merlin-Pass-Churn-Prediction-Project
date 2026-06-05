import os

# Project root directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data Directories
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# Create directories if they don't exist
os.makedirs(RAW_DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

# File Paths
SUBSCRIBERS_PATH = os.path.join(RAW_DATA_DIR, "subscribers.csv")
THEATER_VISITS_PATH = os.path.join(RAW_DATA_DIR, "theater_visits.csv")
NETFLIX_ENGAGEMENT_PATH = os.path.join(RAW_DATA_DIR, "netflix_engagement.csv")

FEATURE_MATRIX_PATH = os.path.join(PROCESSED_DATA_DIR, "feature_matrix.csv")

# Outputs and Reports
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.joblib")
PIPELINE_PATH = os.path.join(MODEL_DIR, "preprocessor.joblib")

# Modeling Parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
CHURN_OBSERVATION_DAYS = 30  # Churn label based on last 30 days of the subscription period
