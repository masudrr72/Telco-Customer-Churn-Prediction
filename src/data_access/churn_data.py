import os
import sys
import sqlite3
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient
from src.constants import DATABASE_NAME
from src.exception import MyException

load_dotenv()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SQL_PATH = os.path.join(PROJECT_ROOT, "sql", "clean_churn.sql")

RAW_TABLES = [
    "raw_demographics",
    "raw_location",
    "raw_population",
    "raw_services",
    "raw_status",
]

class ChurnData:
    def __init__(self):
        client = MongoClient(os.environ["MONGODB_URL_KEY"])
        self.db = client[DATABASE_NAME]

    def export_clean(self) -> pd.DataFrame:
        try:
            conn = sqlite3.connect(":memory:")
            for table_name in RAW_TABLES:
                records = list(self.db[table_name].find({}, {"_id": 0}))
                df = pd.DataFrame(records)
                df.to_sql(table_name, conn, index=False, if_exists="replace")

            with open(SQL_PATH, "r") as f:
                conn.executescript(f.read())

            clean = pd.read_sql_query("SELECT * FROM clean_churn", conn)
            conn.close()
            return clean
        except Exception as e:
            raise MyException(e, sys)
