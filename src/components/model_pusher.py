import sys
from src.entity.artifact_entity import ModelEvaluationArtifact, ModelPusherArtifact
from src.entity.config_entity import ModelPusherConfig
from src.entity.registry_estimator import TelcoChurnEstimator
from src.exception import MyException
from src.logger import logging


class ModelPusher:
    def __init__(
        self,
        model_evaluation_artifact: ModelEvaluationArtifact,
        model_pusher_config: ModelPusherConfig,
    ):
        try:
            self.model_evaluation_artifact = model_evaluation_artifact
            self.model_pusher_config = model_pusher_config
            self.estimator = TelcoChurnEstimator(
                bucket_name=model_pusher_config.bucket_name,
                model_path=model_pusher_config.registry_model_filename,
            )
        except Exception as e:
            raise MyException(e, sys)

    def initiate_model_pusher(self) -> ModelPusherArtifact:
        try:
            logging.info("Starting Model Pusher component...")
            if not self.model_evaluation_artifact.is_model_accepted:
                logging.info("Trained model was not accepted. Skipping registry upload.")
                return ModelPusherArtifact(
                    bucket_name=self.model_pusher_config.bucket_name,
                    registry_model_path=self.model_pusher_config.registry_model_filename,
                )

            self.estimator.save_model(from_file=self.model_evaluation_artifact.trained_model_path)

            model_pusher_artifact = ModelPusherArtifact(
                bucket_name=self.model_pusher_config.bucket_name,
                registry_model_path=self.model_pusher_config.registry_model_filename,
            )
            logging.info(f"Model Pusher completed: {model_pusher_artifact}")
            return model_pusher_artifact
        except Exception as e:
            raise MyException(e, sys)
