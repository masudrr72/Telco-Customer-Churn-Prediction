import os
import sys
import pandas as pd
from src.constants import SCHEMA_FILE_PATH
from src.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from src.entity.config_entity import DataValidationConfig
from src.exception import MyException
from src.logger import logging
from src.utils.main_utils import read_yaml_file, write_yaml_file


class DataValidation:
    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig = DataValidationConfig(),
    ):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config
            self._schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)
        except Exception as e:
            raise MyException(e, sys)

    def validate_number_of_columns(self, dataframe: pd.DataFrame) -> bool:
        try:
            expected_columns = len(self._schema_config["columns"])
            status = len(dataframe.columns) == expected_columns
            logging.info(f"Expected columns: {expected_columns}, Actual: {len(dataframe.columns)} -> Status: {status}")
            return status
        except Exception as e:
            raise MyException(e, sys)

    def is_column_exist(self, dataframe: pd.DataFrame) -> bool:
        try:
            dataframe_columns = dataframe.columns
            missing_columns = []
            for col_dict in self._schema_config["columns"]:
                col_name = list(col_dict.keys())[0]
                if col_name not in dataframe_columns:
                    missing_columns.append(col_name)

            if len(missing_columns) > 0:
                logging.warning(f"Missing columns: {missing_columns}")
                return False
            return True
        except Exception as e:
            raise MyException(e, sys)

    @staticmethod
    def read_data(file_path: str) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            raise MyException(e, sys)

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            logging.info("Starting Data Validation component...")
            validation_error_msg = ""

            train_df = self.read_data(self.data_ingestion_artifact.trained_file_path)
            test_df = self.read_data(self.data_ingestion_artifact.test_file_path)

            if not self.validate_number_of_columns(train_df):
                validation_error_msg += "Columns count mismatch in training dataframe. "
            if not self.validate_number_of_columns(test_df):
                validation_error_msg += "Columns count mismatch in testing dataframe. "
            if not self.is_column_exist(train_df):
                validation_error_msg += "Missing required columns in training dataframe. "
            if not self.is_column_exist(test_df):
                validation_error_msg += "Missing required columns in testing dataframe. "

            validation_status = len(validation_error_msg) == 0

            data_validation_artifact = DataValidationArtifact(
                validation_status=validation_status,
                message=validation_error_msg if validation_error_msg else "Validation passed successfully.",
                validation_report_file_path=self.data_validation_config.validation_report_file_path,
            )

            report_dir = os.path.dirname(self.data_validation_config.validation_report_file_path)
            os.makedirs(report_dir, exist_ok=True)
            write_yaml_file(
                file_path=self.data_validation_config.validation_report_file_path,
                content={
                    "validation_status": validation_status,
                    "message": data_validation_artifact.message,
                },
            )

            logging.info(f"Data Validation completed: {data_validation_artifact}")
            return data_validation_artifact
        except Exception as e:
            raise MyException(e, sys)
