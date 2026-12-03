import os
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
from src.pipeline.prediction_pipeline import ChurnPredictor, CustomerData
from src.pipeline.training_pipeline import TrainPipeline

load_dotenv()

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="End-to-end MLOps API serving XGBoost churn predictions from MongoDB GridFS.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = ChurnPredictor()


class CustomerPayload(BaseModel):
    gender: str = Field(default="Female")
    Age: int = Field(default=35, ge=18, le=100)
    SeniorCitizen: int = Field(default=0, ge=0, le=1)
    Partner: str = Field(default="Yes")
    Dependents: str = Field(default="No")
    Number_of_Dependents: int = Field(default=0, ge=0)
    Population: int = Field(default=25000, ge=0)
    tenure: int = Field(default=12, ge=0)
    PhoneService: str = Field(default="Yes")
    MultipleLines: str = Field(default="No")
    InternetService: str = Field(default="Yes")
    Internet_Type: str = Field(default="Fiber Optic")
    OnlineSecurity: str = Field(default="No")
    OnlineBackup: str = Field(default="No")
    DeviceProtection: str = Field(default="No")
    TechSupport: str = Field(default="No")
    StreamingTV: str = Field(default="Yes")
    StreamingMovies: str = Field(default="Yes")
    Streaming_Music: str = Field(default="No")
    Unlimited_Data: str = Field(default="Yes")
    Contract: str = Field(default="Month-to-Month")
    PaperlessBilling: str = Field(default="Yes")
    PaymentMethod: str = Field(default="Bank Withdrawal")
    MonthlyCharges: float = Field(default=85.5, ge=0.0)
    TotalCharges: float = Field(default=1026.0, ge=0.0)
    Total_Extra_Data_Charges: float = Field(default=0.0, ge=0.0)
    Total_Long_Distance_Charges: float = Field(default=120.0, ge=0.0)


@app.get("/")
def root():
    return {"status": "online", "service": "Telco Customer Churn Prediction API"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict")
def predict_churn(payload: CustomerPayload):
    try:
        customer = CustomerData(**payload.model_dump())
        df = customer.get_data_as_dataframe()
        result = predictor.predict(df)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/train")
def trigger_training(x_admin_token: str = Header(default="")):
    expected_token = os.environ.get("ADMIN_TOKEN", "")
    if not expected_token or x_admin_token != expected_token:
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid ADMIN_TOKEN")
    try:
        pipeline = TrainPipeline()
        pipeline.run_pipeline()
        # Reset cached model so next prediction loads the newly pushed model
        predictor.estimator.loaded_model = None
        return {"status": "success", "message": "Training pipeline completed and model updated."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
