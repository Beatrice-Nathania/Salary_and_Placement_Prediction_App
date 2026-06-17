from pathlib import Path

BASE_DIR      = Path(__file__).resolve().parent.parent
DATA_RAW_DIR  = BASE_DIR / "data" / "raw"
DATA_ING_DIR  = BASE_DIR / "data" / "ingested"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

ARTIFACT_PIPELINE     = ARTIFACTS_DIR / "model_logreg.pkl"
ARTIFACT_PIPELINE_RF    = ARTIFACTS_DIR / "model_RF.pkl"

TARGET_CAR = "placement_status"
DROP_COLS  = ["student_id"]

NUM_FEATURES = ["academic_score_avg", "total_professional_experience", "is_high_achiever", "backlogs", "soft_skill_score", "technical_skill_score","cgpa"]

LG_C = 0.01
LG_MAXITER = 100
LG_PENALTY = "l1"
RFR_MD = 10
RFR_MSS = 10
RFR_N_ESTIMATOR = 200

RANDOM_STATE = 42
TEST_SIZE    = 0.2

MLFLOW_TRACKING_URI = f"sqlite:///{BASE_DIR.parent / 'mlflow1.db'}"
MLFLOW_TRACKING_URI2 = f"sqlite:///{BASE_DIR.parent / 'mlflow2.db'}"
MLFLOW_EXP_PIPELINE = "Placement Status Prediction"
MLFLOW_EXP_PIPELINE_NUM = "Salary Package lpa Prediction"

ACCURACY_THRESHOLD = 0.7
