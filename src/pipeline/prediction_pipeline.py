import sys
import pandas as pd
from src.constants import MODEL_REGISTRY_BUCKET, MODEL_REGISTRY_FILENAME, MODEL_TRAINER_OPTIMAL_THRESHOLD
from src.entity.registry_estimator import TelcoChurnEstimator
from src.exception import MyException
from src.logger import logging


class CustomerData:
    def __init__(
        self,
        gender: str,
        Age: int,
        SeniorCitizen: int,
        Partner: str,
        Dependents: str,
        Number_of_Dependents: int,
        Population: int,
        tenure: int,
        PhoneService: str,
        MultipleLines: str,
        InternetService: str,
        Internet_Type: str,
        OnlineSecurity: str,
        OnlineBackup: str,
        DeviceProtection: str,
        TechSupport: str,
        StreamingTV: str,
        StreamingMovies: str,
        Streaming_Music: str,
        Unlimited_Data: str,
        Contract: str,
        PaperlessBilling: str,
        PaymentMethod: str,
        MonthlyCharges: float,
        TotalCharges: float,
        Total_Extra_Data_Charges: float,
        Total_Long_Distance_Charges: float,
    ):
        self.gender = gender
        self.Age = Age
        self.SeniorCitizen = SeniorCitizen
        self.Partner = Partner
        self.Dependents = Dependents
        self.Number_of_Dependents = Number_of_Dependents
        self.Population = Population
        self.tenure = tenure
        self.PhoneService = PhoneService
        self.MultipleLines = MultipleLines
        self.InternetService = InternetService
        self.Internet_Type = Internet_Type
        self.OnlineSecurity = OnlineSecurity
        self.OnlineBackup = OnlineBackup
        self.DeviceProtection = DeviceProtection
        self.TechSupport = TechSupport
        self.StreamingTV = StreamingTV
        self.StreamingMovies = StreamingMovies
        self.Streaming_Music = Streaming_Music
        self.Unlimited_Data = Unlimited_Data
        self.Contract = Contract
        self.PaperlessBilling = PaperlessBilling
        self.PaymentMethod = PaymentMethod
        self.MonthlyCharges = MonthlyCharges
        self.TotalCharges = TotalCharges
        self.Total_Extra_Data_Charges = Total_Extra_Data_Charges
        self.Total_Long_Distance_Charges = Total_Long_Distance_Charges

    def get_data_as_dataframe(self) -> pd.DataFrame:
        try:
            custom_data_input_dict = {
                "gender": [self.gender],
                "Age": [self.Age],
                "SeniorCitizen": [self.SeniorCitizen],
                "Partner": [self.Partner],
                "Dependents": [self.Dependents],
                "Number_of_Dependents": [self.Number_of_Dependents],
                "Population": [self.Population],
                "tenure": [self.tenure],
                "PhoneService": [self.PhoneService],
                "MultipleLines": [self.MultipleLines],
                "InternetService": [self.InternetService],
                "Internet_Type": [self.Internet_Type],
                "OnlineSecurity": [self.OnlineSecurity],
                "OnlineBackup": [self.OnlineBackup],
                "DeviceProtection": [self.DeviceProtection],
                "TechSupport": [self.TechSupport],
                "StreamingTV": [self.StreamingTV],
                "StreamingMovies": [self.StreamingMovies],
                "Streaming_Music": [self.Streaming_Music],
                "Unlimited_Data": [self.Unlimited_Data],
                "Contract": [self.Contract],
                "PaperlessBilling": [self.PaperlessBilling],
                "PaymentMethod": [self.PaymentMethod],
                "MonthlyCharges": [self.MonthlyCharges],
                "TotalCharges": [self.TotalCharges],
                "Total_Extra_Data_Charges": [self.Total_Extra_Data_Charges],
                "Total_Long_Distance_Charges": [self.Total_Long_Distance_Charges],
            }
            return pd.DataFrame(custom_data_input_dict)
        except Exception as e:
            raise MyException(e, sys)


class ChurnPredictor:
    def __init__(self):
        try:
            self.estimator = TelcoChurnEstimator(
                bucket_name=MODEL_REGISTRY_BUCKET,
                model_path=MODEL_REGISTRY_FILENAME,
            )
        except Exception as e:
            raise MyException(e, sys)

    def predict(self, dataframe: pd.DataFrame) -> dict:
        try:
            logging.info("Running churn prediction via registry estimator...")
            prob = float(self.estimator.predict_proba(dataframe)[0])
            pred = int(prob >= MODEL_TRAINER_OPTIMAL_THRESHOLD)
            risk_level = "High Risk" if pred == 1 else ("Medium Risk" if prob >= 0.40 else "Low Risk")
            return {
                "churn_prediction": pred,
                "churn_probability": round(prob, 4),
                "threshold_used": MODEL_TRAINER_OPTIMAL_THRESHOLD,
                "risk_level": risk_level,
            }
        except Exception as e:
            raise MyException(e, sys)
