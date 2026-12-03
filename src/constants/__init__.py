import os

# Database & Registry Constants
DATABASE_NAME = "telco-churn"
COLLECTION_NAME = "telco_raw"
MONGODB_URL_KEY = "MONGODB_URL_KEY"
MODEL_REGISTRY_BUCKET = "model_registry"
MODEL_REGISTRY_FILENAME = "telco_churn_model.pkl"

# Pipeline & Artifact Constants
PIPELINE_NAME: str = "telco_churn"
ARTIFACT_DIR: str = "artifact"
FILE_NAME: str = "clean_churn.csv"
TRAIN_FILE_NAME: str = "train.csv"
TEST_FILE_NAME: str = "test.csv"
PREPROCSSING_OBJECT_FILE_NAME: str = "preprocessing.pkl"
MODEL_FILE_NAME: str = "model.pkl"
SCHEMA_FILE_PATH: str = os.path.join("config", "schema.yaml")
TARGET_COLUMN: str = "Churn"

# Data Ingestion Constants
DATA_INGESTION_DIR_NAME: str = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR: str = "feature_store"
DATA_INGESTION_INGESTED_DIR: str = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO: float = 0.2

# Data Validation Constants
DATA_VALIDATION_DIR_NAME: str = "data_validation"
DATA_VALIDATION_REPORT_FILE_NAME: str = "report.yaml"

# Data Transformation Constants
DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR: str = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR: str = "transformed_object"

# Model Trainer Constants (Locked from Notebook Winner)
MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR: str = "trained_model"
MODEL_TRAINER_EXPECTED_SCORE: float = 0.85
MODEL_TRAINER_SCALE_POS_WEIGHT: float = 2.77
MODEL_TRAINER_OPTIMAL_THRESHOLD: float = 0.6351
MODEL_TRAINER_BEST_PARAMS: dict = {
    "subsample": 0.7,
    "reg_lambda": 5,
    "reg_alpha": 1,
    "n_estimators": 500,
    "min_child_weight": 3,
    "max_depth": 4,
    "learning_rate": 0.01,
    "colsample_bytree": 0.7,
}

# Model Evaluation Constants
MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE: float = 0.01
