import sys
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier
from src.constants import (
    MODEL_TRAINER_BEST_PARAMS,
    MODEL_TRAINER_OPTIMAL_THRESHOLD,
    MODEL_TRAINER_SCALE_POS_WEIGHT,
)
from src.entity.artifact_entity import (
    ClassificationMetricArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from src.entity.config_entity import ModelTrainerConfig
from src.entity.estimator import MyModel
from src.exception import MyException
from src.logger import logging
from src.utils.main_utils import load_numpy_array_data, load_object, save_object

try:
    import mlflow
    import mlflow.xgboost
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


class ModelTrainer:
    def __init__(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_config: ModelTrainerConfig = ModelTrainerConfig(),
    ):
        try:
            self.data_transformation_artifact = data_transformation_artifact
            self.model_trainer_config = model_trainer_config
        except Exception as e:
            raise MyException(e, sys)

    def get_model_object_and_report(self, train: np.array, test: np.array):
        try:
            logging.info("Splitting transformed numpy arrays into X_train, y_train, X_test, y_test...")
            X_train, y_train, X_test, y_test = (
                train[:, :-1],
                train[:, -1],
                test[:, :-1],
                test[:, -1],
            )

            model = XGBClassifier(
                scale_pos_weight=MODEL_TRAINER_SCALE_POS_WEIGHT,
                eval_metric="logloss",
                random_state=42,
                **MODEL_TRAINER_BEST_PARAMS,
            )

            logging.info("Fitting tuned XGBClassifier model...")
            model.fit(X_train, y_train)

            y_probs = model.predict_proba(X_test)[:, 1]
            y_pred = (y_probs >= MODEL_TRAINER_OPTIMAL_THRESHOLD).astype(int)

            metric_artifact = ClassificationMetricArtifact(
                roc_auc_score=round(float(roc_auc_score(y_test, y_probs)), 4),
                pr_auc_score=round(float(average_precision_score(y_test, y_probs)), 4),
                f1_score=round(float(f1_score(y_test, y_pred)), 4),
                precision_score=round(float(precision_score(y_test, y_pred)), 4),
                recall_score=round(float(recall_score(y_test, y_pred)), 4),
            )
            return model, metric_artifact
        except Exception as e:
            raise MyException(e, sys)

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        try:
            logging.info("Starting Model Trainer component...")
            train_arr = load_numpy_array_data(self.data_transformation_artifact.transformed_train_file_path)
            test_arr = load_numpy_array_data(self.data_transformation_artifact.transformed_test_file_path)

            trained_model, metric_artifact = self.get_model_object_and_report(train=train_arr, test=test_arr)

            if metric_artifact.roc_auc_score < self.model_trainer_config.expected_accuracy:
                raise Exception(
                    f"Trained model ROC-AUC ({metric_artifact.roc_auc_score}) is below expected threshold "
                    f"({self.model_trainer_config.expected_accuracy})"
                )

            if MLFLOW_AVAILABLE:
                mlflow.set_experiment("telco-churn-prediction")
                with mlflow.start_run():
                    mlflow.log_params(MODEL_TRAINER_BEST_PARAMS)
                    mlflow.log_param("scale_pos_weight", MODEL_TRAINER_SCALE_POS_WEIGHT)
                    mlflow.log_param("optimal_threshold", MODEL_TRAINER_OPTIMAL_THRESHOLD)
                    mlflow.log_metric("roc_auc", metric_artifact.roc_auc_score)
                    mlflow.log_metric("pr_auc", metric_artifact.pr_auc_score)
                    mlflow.log_metric("f1_score", metric_artifact.f1_score)
                    mlflow.log_metric("precision", metric_artifact.precision_score)
                    mlflow.log_metric("recall", metric_artifact.recall_score)
                    mlflow.xgboost.log_model(trained_model, name="xgboost_model")

            preprocessing_obj = load_object(self.data_transformation_artifact.transformed_object_file_path)
            my_model = MyModel(
                preprocessing_object=preprocessing_obj,
                trained_model_object=trained_model,
                threshold=MODEL_TRAINER_OPTIMAL_THRESHOLD,
            )

            save_object(self.model_trainer_config.trained_model_file_path, my_model)

            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                metric_artifact=metric_artifact,
            )
            logging.info(f"Model Trainer completed: {model_trainer_artifact}")
            return model_trainer_artifact
        except Exception as e:
            raise MyException(e, sys)
