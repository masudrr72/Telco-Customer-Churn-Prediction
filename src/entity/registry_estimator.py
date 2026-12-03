import sys
import pandas as pd
from src.cloud_storage.mongo_storage import MongoModelStorage
from src.constants import DATABASE_NAME, MODEL_REGISTRY_BUCKET, MODEL_REGISTRY_FILENAME
from src.entity.estimator import MyModel
from src.exception import MyException


class TelcoChurnEstimator:
    def __init__(
        self,
        bucket_name: str = MODEL_REGISTRY_BUCKET,
        model_path: str = MODEL_REGISTRY_FILENAME,
    ):
        self.bucket_name = bucket_name
        self.model_path = model_path
        self.storage = MongoModelStorage(database_name=DATABASE_NAME, bucket_name=bucket_name)
        self.loaded_model: MyModel = None

    def is_model_present(self) -> bool:
        try:
            return self.storage.model_exists(filename=self.model_path)
        except Exception as e:
            raise MyException(e, sys)

    def load_model(self) -> MyModel:
        try:
            return self.storage.load_model(filename=self.model_path)
        except Exception as e:
            raise MyException(e, sys)

    def save_model(self, from_file: str) -> None:
        try:
            self.storage.save_model(local_model_path=from_file, filename=self.model_path)
        except Exception as e:
            raise MyException(e, sys)

    def predict(self, dataframe: pd.DataFrame):
        try:
            if self.loaded_model is None:
                self.loaded_model = self.load_model()
            return self.loaded_model.predict(dataframe=dataframe)
        except Exception as e:
            raise MyException(e, sys)

    def predict_proba(self, dataframe: pd.DataFrame):
        try:
            if self.loaded_model is None:
                self.loaded_model = self.load_model()
            return self.loaded_model.predict_proba(dataframe=dataframe)
        except Exception as e:
            raise MyException(e, sys)
