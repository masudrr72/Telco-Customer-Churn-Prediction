import os
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import uvicorn
from src.pipeline.prediction_pipeline import ChurnPredictor, CustomerData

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


@app.get("/", response_class=HTMLResponse)
def home_ui():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1.0" />
        <title>Telco Customer Churn Predictor</title>
        <style>
            body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 2rem; }
            .container { max-width: 1050px; margin: auto; }
            .header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; border-bottom: 1px solid #334155; padding-bottom: 1rem; margin-bottom: 1.5rem; }
            .header h1 { margin: 0; font-size: 1.6rem; color: #38bdf8; }
            .badge { background: #1e293b; border: 1px solid #334155; padding: 0.4rem 0.8rem; border-radius: 6px; font-size: 0.85rem; color: #94a3b8; text-decoration: none; }
            .badge:hover { border-color: #38bdf8; color: #f8fafc; }
            .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1.2rem; }
            .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 1.2rem; }
            .card h3 { margin-top: 0; color: #e2e8f0; font-size: 1.05rem; border-bottom: 1px solid #334155; padding-bottom: 0.5rem; }
            .field { margin-bottom: 0.8rem; }
            label { display: block; font-size: 0.82rem; color: #94a3b8; margin-bottom: 0.25rem; }
            input, select { width: 100%; padding: 0.5rem; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; box-sizing: border-box; }
            .btn { width: 100%; margin-top: 1.5rem; padding: 0.9rem; background: #0284c7; color: white; border: none; border-radius: 8px; font-size: 1rem; font-weight: 600; cursor: pointer; }
            .btn:hover { background: #0369a1; }
            .result { margin-top: 1.5rem; padding: 1.2rem; border-radius: 10px; background: #1e293b; border: 1px solid #334155; display: none; }
            .high { border-left: 6px solid #ef4444; }
            .low { border-left: 6px solid #22c55e; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <div>
                    <h1>Telco Customer Churn Prediction</h1>
                    <p style="margin: 0.3rem 0 0; color: #94a3b8; font-size: 0.9rem;">XGBoost MLOps Pipeline | Test ROC-AUC: 0.8899 | Threshold: 0.6351</p>
                </div>
                <a class="badge" href="/docs" target="_blank">Open Swagger API (/docs)</a>
            </div>

            <form id="predictForm">
                <div class="grid">
                    <div class="card">
                        <h3>1. Demographics & Location</h3>
                        <div class="field"><label>Gender</label><select name="gender"><option>Female</option><option>Male</option></select></div>
                        <div class="field"><label>Age</label><input type="number" name="Age" value="35" min="18" max="100" required /></div>
                        <div class="field"><label>Senior Citizen</label><select name="SeniorCitizen"><option value="0">No (0)</option><option value="1">Yes (1)</option></select></div>
                        <div class="field"><label>Partner</label><select name="Partner"><option>Yes</option><option>No</option></select></div>
                        <div class="field"><label>Dependents</label><select name="Dependents"><option>No</option><option>Yes</option></select></div>
                        <div class="field"><label>Number of Dependents</label><input type="number" name="Number_of_Dependents" value="0" min="0" required /></div>
                        <div class="field"><label>Area Population</label><input type="number" name="Population" value="25000" min="0" required /></div>
                    </div>

                    <div class="card">
                        <h3>2. Subscribed Services</h3>
                        <div class="field"><label>Tenure (Months)</label><input type="number" name="tenure" value="12" min="0" max="72" required /></div>
                        <div class="field"><label>Phone Service</label><select name="PhoneService"><option>Yes</option><option>No</option></select></div>
                        <div class="field"><label>Multiple Lines</label><select name="MultipleLines"><option>No</option><option>Yes</option></select></div>
                        <div class="field"><label>Internet Service</label><select name="InternetService"><option>Yes</option><option>No</option></select></div>
                        <div class="field"><label>Internet Type</label><select name="Internet_Type"><option>Fiber Optic</option><option>Cable</option><option>DSL</option><option>No Network</option></select></div>
                        <div class="field"><label>Online Security</label><select name="OnlineSecurity"><option>No</option><option>Yes</option></select></div>
                        <div class="field"><label>Online Backup</label><select name="OnlineBackup"><option>No</option><option>Yes</option></select></div>
                        <div class="field"><label>Device Protection</label><select name="DeviceProtection"><option>No</option><option>Yes</option></select></div>
                        <div class="field"><label>Tech Support</label><select name="TechSupport"><option>No</option><option>Yes</option></select></div>
                    </div>

                    <div class="card">
                        <h3>3. Streaming & Billing</h3>
                        <div class="field"><label>Streaming TV</label><select name="StreamingTV"><option>Yes</option><option>No</option></select></div>
                        <div class="field"><label>Streaming Movies</label><select name="StreamingMovies"><option>Yes</option><option>No</option></select></div>
                        <div class="field"><label>Streaming Music</label><select name="Streaming_Music"><option>No</option><option>Yes</option></select></div>
                        <div class="field"><label>Unlimited Data</label><select name="Unlimited_Data"><option>Yes</option><option>No</option></select></div>
                        <div class="field"><label>Contract Type</label><select name="Contract"><option>Month-to-Month</option><option>One Year</option><option>Two Year</option></select></div>
                        <div class="field"><label>Paperless Billing</label><select name="PaperlessBilling"><option>Yes</option><option>No</option></select></div>
                        <div class="field"><label>Payment Method</label><select name="PaymentMethod"><option>Bank Withdrawal</option><option>Credit Card</option><option>Mailed Check</option></select></div>
                        <div class="field"><label>Monthly Charges ($)</label><input type="number" step="0.01" name="MonthlyCharges" value="85.50" required /></div>
                        <div class="field"><label>Total Charges ($)</label><input type="number" step="0.01" name="TotalCharges" value="1026.00" required /></div>
                        <div class="field"><label>Extra Data Charges ($)</label><input type="number" step="0.01" name="Total_Extra_Data_Charges" value="0.00" required /></div>
                        <div class="field"><label>Long Distance Charges ($)</label><input type="number" step="0.01" name="Total_Long_Distance_Charges" value="120.00" required /></div>
                    </div>
                </div>

                <button type="submit" class="btn" id="submitBtn">Predict Churn Risk</button>
            </form>

            <div id="resultBox" class="result"></div>
        </div>

        <script>
            document.getElementById("predictForm").addEventListener("submit", async function(e) {
                e.preventDefault();
                const btn = document.getElementById("submitBtn");
                const box = document.getElementById("resultBox");
                btn.disabled = true;
                btn.innerText = "Scoring customer profile...";

                const formData = new FormData(e.target);
                const payload = {};
                const intFields = ["Age", "SeniorCitizen", "Number_of_Dependents", "Population", "tenure"];
                const floatFields = ["MonthlyCharges", "TotalCharges", "Total_Extra_Data_Charges", "Total_Long_Distance_Charges"];

                for (const [key, val] of formData.entries()) {
                    if (intFields.includes(key)) payload[key] = parseInt(val, 10);
                    else if (floatFields.includes(key)) payload[key] = parseFloat(val);
                    else payload[key] = val;
                }

                try {
                    const res = await fetch("/predict", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(payload)
                    });
                    const data = await res.json();
                    if (!res.ok) throw new Error(data.detail || "Prediction failed");

                    const probPct = (data.churn_probability * 100).toFixed(2);
                    const threshPct = (data.threshold_used * 100).toFixed(2);
                    const isChurn = data.churn_prediction === 1;
                    const titleColor = isChurn ? "#f87171" : "#4ade80";
                    const titleText = isChurn ? "High Churn Risk Detected" : "Customer Likely to Stay";

                    box.style.display = "block";
                    box.className = "result " + (isChurn ? "high" : "low");
                    box.innerHTML =
                        '<h3 style="margin-top:0; color:' + titleColor + ';">' +
                        titleText + ' (' + data.risk_level + ')</h3>' +
                        '<p style="margin:0.4rem 0;"><strong>Churn Probability:</strong> ' + probPct + '% (Decision Threshold: ' + threshPct + '%)</p>' +
                        '<p style="margin:0.4rem 0; color:#94a3b8; font-size:0.9rem;">Served live from MongoDB GridFS Model Registry via FastAPI.</p>';
                    box.scrollIntoView({ behavior: "smooth" });
                } catch (err) {
                    box.style.display = "block";
                    box.className = "result high";
                    box.innerHTML = '<p style="color:#f87171; margin:0;">Error: ' + err.message + '</p>';
                } finally {
                    btn.disabled = false;
                    btn.innerText = "Predict Churn Risk";
                }
            });
        </script>
    </body>
    </html>
    """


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
        from src.pipeline.training_pipeline import TrainPipeline

        pipeline = TrainPipeline()
        pipeline.run_pipeline()
        predictor.estimator.loaded_model = None
        return {"status": "success", "message": "Training pipeline completed and model updated."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)