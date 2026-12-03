import sys
import pandas as pd
from src.constants import MODEL_TRAINER_OPTIMAL_THRESHOLD
from src.exception import MyException
from src.logger import logging
from src.utils.feature_engineering import add_features


class MyModel:
    def __init__(
        self,
        preprocessing_object: object,
        trained_model_object: object,
        threshold: float = MODEL_TRAINER_OPTIMAL_THRESHOLD,
    ):
        self.preprocessing_object = preprocessing_object
        self.trained_model_object = trained_model_object
        self.threshold = threshold

    def predict_proba(self, dataframe: pd.DataFrame):
        try:
            logging.info("Applying feature engineering and preprocessing for probability prediction...")
            featured_df = add_features(dataframe)
            transformed_feature = self.preprocessing_object.transform(featured_df)
            return self.trained_model_object.predict_proba(transformed_feature)[:, 1]
        except Exception as e:
            raise MyException(e, sys)

    def predict(self, dataframe: pd.DataFrame):
        try:
            probs = self.predict_proba(dataframe)
            return (probs >= self.threshold).astype(int)
        except Exception as e:
            raise MyException(e, sys)
