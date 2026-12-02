import os
from pathlib import Path

list_of_files = [
    "src/__init__.py",
    "src/components/__init__.py",
    "src/components/data_ingestion.py",
    "src/components/data_validation.py",
    "src/components/data_transformation.py",
    "src/components/model_trainer.py",
    "src/components/model_evaluation.py",
    "src/components/model_pusher.py",
    "src/configuration/__init__.py",
    "src/configuration/mongo_db_connection.py",
    "src/cloud_storage/__init__.py",
    "src/cloud_storage/mongo_storage.py",
    "src/data_access/__init__.py",
    "src/data_access/churn_data.py",
    "src/constants/__init__.py",
    "src/entity/__init__.py",
    "src/entity/config_entity.py",
    "src/entity/artifact_entity.py",
    "src/entity/estimator.py",
    "src/entity/registry_estimator.py",
    "src/exception/__init__.py",
    "src/logger/__init__.py",
    "src/pipeline/__init__.py",
    "src/pipeline/training_pipeline.py",
    "src/utils/__init__.py",
    "src/utils/main_utils.py",
    "src/utils/mlflow_utils.py",
    "src/utils/feature_engineering.py",
    "frontend/streamlit_app.py",
    "frontend/requirements-frontend.txt",
    "scripts/load_to_mongo.py",
    "sql/clean_churn.sql",
    "sql/eda_queries.sql",
    "tests/test_smoke.py",
    ".github/workflows/ci.yml",
    ".github/workflows/train.yml",
    "app.py",
    "demo.py",
    "setup.py",
    "pyproject.toml",
    "requirements.txt",
    "requirements-serve.txt",
    "Dockerfile",
    "Dockerfile.frontend",
    ".dockerignore",
    "config/schema.yaml",
    "notebook/01_cleaning_eda.ipynb",
    "notebook/02_model_selection.ipynb",
]

for filepath in list_of_files:
    filepath = Path(filepath)
    filedir, filename = os.path.split(filepath)

    if filedir != "":
        os.makedirs(filedir, exist_ok=True)

    if (not os.path.exists(filepath)) or (os.path.getsize(filepath) == 0):
        with open(filepath, "w") as f:
            pass
    else:
        print(f"File already exists: {filepath}")

print("All project files and folders created successfully!")
