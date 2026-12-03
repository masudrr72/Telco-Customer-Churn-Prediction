import sys
from dataclasses import dataclass
from typing import Optional
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.constants import SCHEMA_FILE_PATH, TARGET_COLUMN
from src.entity.artifact_entity import (
    DataIngestionArtifact,
    ModelEvaluationArtifact,
    ModelTrainerArtifact,
)
from src.entity.config_entity import ModelEvaluationConfig
from src.entity.estimator import MyModel
from src.entity.registry_estimator import TelcoChurnEstimator
from src.exception import MyException
from src.logger import logging
from src.utils.main_utils import load_object, read_yaml_file


@dataclass
class EvaluateModelResponse:
    trained_model_roc_auc: float
    best_model_roc_auc: float
    is_model_accepted: bool
    difference: float


class ModelEvaluation:
    def __init__(
        self,
        model_eval_config: ModelEvaluationConfig,
        data_ingestion_artifact: DataIngestionArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
    ):
        try:
            self.model_eval_config = model_eval_config
            self.data_ingestion_artifact = data_ingestion_artifact
            self.model_trainer_artifact = model_trainer_artifact
            self._schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)
        except Exception as e:
            raise MyException(e, sys)

    def get_best_model(self) -> Optional[TelcoChurnEstimator]:
        try:
            estimator = TelcoChurnEstimator(
                bucket_name=self.model_eval_config.bucket_name,
                model_path=self.model_eval_config.registry_model_filename,
            )
            if estimator.is_model_present():
                return estimator
            return None
        except Exception as e:
            raise MyException(e, sys)

    def evaluate_model(self) -> EvaluateModelResponse:
        try:
            test_df = pd.read_csv(self.data_ingestion_artifact.test_file_path)
            drop_cols = self._schema_config["drop_columns"]

            X_test = test_df.drop(columns=[TARGET_COLUMN] + drop_cols, errors="ignore")
            y_test = test_df[TARGET_COLUMN]

            trained_model: MyModel = load_object(
                file_path=self.model_trainer_artifact.trained_model_file_path
            )
            trained_probs = trained_model.predict_proba(X_test)
            trained_model_roc_auc = round(float(roc_auc_score(y_test, trained_probs)), 4)

            best_model_roc_auc = None
            best_model = self.get_best_model()

            if best_model is not None:
                logging.info("Production model found in GridFS registry. Evaluating on test set...")
                prod_probs = best_model.predict_proba(X_test)
                best_model_roc_auc = round(float(roc_auc_score(y_test, prod_probs)), 4)

            tmp_best_score = 0.0 if best_model_roc_auc is None else best_model_roc_auc
            difference = round(trained_model_roc_auc - tmp_best_score, 4)

            is_model_accepted = (
                True
                if best_model_roc_auc is None
                else (difference >= self.model_eval_config.changed_threshold_score)
            )

            result = EvaluateModelResponse(
                trained_model_roc_auc=trained_model_roc_auc,
                best_model_roc_auc=tmp_best_score,
                is_model_accepted=is_model_accepted,
                difference=difference,
            )
            logging.info(f"Model Evaluation result: {result}")
            return result
        except Exception as e:
            raise MyException(e, sys)

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        try:
            logging.info("Starting Model Evaluation component...")
            eval_response = self.evaluate_model()

            model_evaluation_artifact = ModelEvaluationArtifact(
                is_model_accepted=eval_response.is_model_accepted,
                changed_accuracy=eval_response.difference,
                registry_model_path=self.model_eval_config.registry_model_filename,
                trained_model_path=self.model_trainer_artifact.trained_model_file_path,
            )
            logging.info(f"Model Evaluation completed: {model_evaluation_artifact}")
            return model_evaluation_artifact
        except Exception as e:
            raise MyException(e, sys)
