import os
import pickle
import sys
import gridfs
from pymongo import MongoClient
from src.constants import DATABASE_NAME, MODEL_REGISTRY_BUCKET, MONGODB_URL_KEY
from src.exception import MyException
from src.logger import logging


class MongoModelStorage:
    def __init__(
        self,
        database_name: str = DATABASE_NAME,
        bucket_name: str = MODEL_REGISTRY_BUCKET,
    ):
        try:
            mongo_url = os.environ[MONGODB_URL_KEY]
            self.client = MongoClient(mongo_url)
            self.db = self.client[database_name]
            self.fs = gridfs.GridFS(self.db, collection=bucket_name)
        except Exception as e:
            raise MyException(e, sys)

    def model_exists(self, filename: str) -> bool:
        try:
            return self.fs.exists({"filename": filename})
        except Exception as e:
            raise MyException(e, sys)

    def save_model(self, local_model_path: str, filename: str) -> None:
        try:
            logging.info(f"Uploading model '{local_model_path}' to MongoDB GridFS as '{filename}'...")
            # Delete older versions with the same filename to keep Atlas free-tier storage clean
            for old_file in self.fs.find({"filename": filename}):
                self.fs.delete(old_file._id)

            with open(local_model_path, "rb") as f:
                self.fs.put(f.read(), filename=filename)
            logging.info(f"Model '{filename}' saved successfully to MongoDB GridFS.")
        except Exception as e:
            raise MyException(e, sys)

    def load_model(self, filename: str):
        try:
            if not self.model_exists(filename):
                return None
            logging.info(f"Loading model '{filename}' from MongoDB GridFS...")
            grid_out = self.fs.find_one({"filename": filename})
            return pickle.loads(grid_out.read())
        except Exception as e:
            raise MyException(e, sys)
