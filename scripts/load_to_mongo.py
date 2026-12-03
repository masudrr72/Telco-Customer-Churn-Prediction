import os
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

client = MongoClient(os.environ['MONGODB_URL_KEY'])
db = client[os.environ['DATABASE_NAME']]


TABLES = {
    'raw_demographics': 'data/raw/Telco_customer_churn_demographics.xlsx',
    'raw_location': 'data/raw/Telco_customer_churn_location.xlsx',
    'raw_population': 'data/raw/Telco_customer_churn_population.xlsx',
    'raw_services': 'data/raw/Telco_customer_churn_services.xlsx',
    'raw_status': 'data/raw/Telco_customer_churn_status.xlsx',
}

for collection_name, filepath in TABLES.items():
    df = pd.read_excel(filepath)
    # Column name correction
    df.columns = [c.strip().replace(' ', '_') for c in df.columns]
    
    col = db[collection_name]
    col.delete_many({})
    col.insert_many(df.to_dict('records'))
    print(f"Loaded {col.count_documents({})} rows into '{collection_name}'")
