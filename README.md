# 📡 Telco Customer Churn Prediction | End-to-End MLOps Project

![Python](https://img.shields.io/badge/Python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![Docker](https://img.shields.io/badge/Docker-Container-blue)
![Azure](https://img.shields.io/badge/Azure-Web_App-0078D4)
![GitHub Actions](https://img.shields.io/badge/GitHub-Actions-2088FF)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange)
![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-0194E2)
![License](https://img.shields.io/badge/License-MIT-success)


An industry-standard **End-to-End Machine Learning MLOps Project** that predicts whether a telecom customer is likely to churn. This project demonstrates a complete production ML workflow—from multi-table relational SQL joins over MongoDB Atlas to cloud deployment—using **FastAPI, Docker, Render, GitHub Actions, MongoDB GridFS, and MLflow**.

---

# 🌐 Live Demo

**🚀 Web Application:** https://telco-customer-churn-prediction-enh6.onrender.com

**📄 Swagger API:** https://telco-customer-churn-prediction-enh6.onrender.com/docs

*(Note: Hosted on Render's free tier—if the service spins down after inactivity, the first request may take ~40–50 seconds to wake up.)*

---

# ✨ Project Highlights

- 🚀 End-to-End Machine Learning Pipeline
- 🗄️ Multi-Table Relational SQLite Join over 5 MongoDB Atlas Collections
- 🤖 Tuned XGBoost Classification Model with Custom Decision Threshold (`0.6351`)
- 📊 Automated Schema & Data Drift Validation (`schema.yaml`)
- 🧪 MLflow Experiment Tracking (params, metrics, model artifacts)
- 📦 MongoDB GridFS Model Registry (Champion vs. Challenger Promotion Gate)
- ⚡ FastAPI REST API + Built-in Interactive Dark Web UI
- 🎨 Optional Streamlit Analytics Dashboard (`frontend/streamlit_app.py`)
- 🐳 Slim Docker Containerization (`<512 MB` RAM footprint)
- 🔄 GitHub Actions CI/CD with Render Deploy Hook
- 🌍 Render Cloud Deployment
- 📝 Logging & Custom Exception Handling
- 🏗️ Production-Ready Modular Architecture

---

# 🏗️ System Architecture

```text
MongoDB Atlas (5 Normalized Tables)
      │
      ▼
Data Ingestion (In-Memory SQLite Relational JOIN)
      │
      ▼
Data Validation (schema.yaml Enforcement)
      │
      ▼
Data Transformation (Domain Feature Engineering + ColumnTransformer)
      │
      ▼
Model Training ─────────► MLflow Tracking
      │                   (params, metrics,
      ▼                    xgboost artifact)
Model Evaluation ───────► Champion vs. Challenger Comparison
      │                   (ROC-AUC gate, accept/reject)
      ▼
MongoDB GridFS (Model Registry)
      │
      ▼
Prediction Pipeline (Threshold = 0.6351)
      │
      ▼
FastAPI + Built-in Web UI
      │
      ▼
Slim Docker Container
      │
      ▼
Render Web Service ◄──── GitHub Actions CI/CD
```

MLflow tracks training runs for experiment visibility and reproducibility. **MongoDB GridFS** remains the single source of truth for the deployed production model—MLflow observes the pipeline, while `ModelEvaluation` governs promotion to production.

---

# 📊 Dataset

| Property | Value |
| :--- | :--- |
| **Source Structure** | 5 Normalized Collections (`demographics`, `location`, `services`, `status`, `population`) |
| **Total Records** | 7,043 Customers |
| **Raw & Engineered Features** | 27 Raw Features + Domain Ratio & Service Bundle Features |
| **Target Variable** | `Churn` (`1` = Churned, `0` = Retained) |
| **Problem Type** | Imbalanced Binary Classification |
| **Primary Metric** | ROC-AUC (with PR-AUC & F1-Score) |

---

# 🔍 Key Insights

- **Month-to-Month contracts** exhibit substantially higher churn rates compared to One-Year and Two-Year contracts.
- **Early-tenure customers (first 12 months)** carry the highest attrition risk before long-term service stickiness develops.
- **Fiber Optic users without Tech Support or Online Security** show elevated churn propensity relative to bundled subscribers.
- **Automated payment methods** (Bank Withdrawal / Credit Card) correlate with stronger retention than Mailed Check billing.
- **Threshold optimization (`0.6351`)** alongside `scale_pos_weight` significantly improves precision-recall trade-offs for targeted retention campaigns.

---

# ⚙️ Machine Learning Pipeline

1. **Data Ingestion** — Extracts 5 collections from MongoDB Atlas and executes `sql/clean_churn.sql` via SQLite to produce a unified dataset and stratified train/test splits.
2. **Data Validation** — Verifies column counts, feature names, and data types against `config/schema.yaml`, generating `report.yaml`.
3. **Data Transformation** — Applies domain feature engineering (`utils/feature_engineering.py`) and `ColumnTransformer` preprocessing (`preprocessing.pkl`).
4. **Model Training** — Fits tuned `XGBClassifier` with `scale_pos_weight` and logs hyperparameters, metrics, and model artifacts to MLflow.
5. **Model Evaluation** — Scores the candidate `MyModel` bundle against the active MongoDB GridFS model using Test ROC-AUC.
6. **Model Registry (`ModelPusher`)** — Uploads accepted `MyModel` (`preprocessor` + `XGBClassifier` + `threshold=0.6351`) to MongoDB GridFS.
7. **Prediction Pipeline** — Loads the active GridFS model inside FastAPI to serve real-time probabilities and risk tiers.

---

# 🤖 Model Information

### Models Evaluated

- Logistic Regression
- Random Forest
- Gradient Boosting
- LightGBM
- CatBoost
- **XGBoost (Selected Champion)**

### Final Model Performance

- **Algorithm:** Tuned `XGBClassifier`
- **Test ROC-AUC:** **0.8899** (Primary Metric)
- **Optimal Decision Threshold:** **0.6351**
- **Class Imbalance Handling:** `scale_pos_weight` + validation threshold tuning

---

# 🧪 Experiment Tracking with MLflow

Every local training run logs a complete lifecycle record to MLflow:

- **Parameters:** `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `scale_pos_weight`, and `optimal_threshold`
- **Metrics:** `roc_auc`, `pr_auc`, `f1_score`, `precision`, and `recall`
- **Artifacts:** Trained XGBoost model logged via MLflow's native `xgboost` flavor


# 🛠️ Technology Stack

| Category | Technology |
| :--- | :--- |
| **Language** | Python 3.12 |
| **Machine Learning** | Scikit-Learn, XGBoost |
| **Data Processing** | Pandas, NumPy, SQLite (Relational Join) |
| **Experiment Tracking** | MLflow |
| **Database & Model Registry** | MongoDB Atlas & MongoDB GridFS |
| **API & Web UI** | FastAPI, Uvicorn, Pydantic, HTML/CSS/JS |
| **Optional Dashboard** | Streamlit |
| **Containerization** | Docker (`python:3.12-slim`) |
| **Cloud Deployment** | Render Web Service |
| **CI/CD** | GitHub Actions |
| **Version Control** | Git & GitHub |

---

# 📂 Project Structure

```text
Telco-Customer-Churn-Prediction/
├── .github/
│   └── workflows/
│       └── ci-cd.yml                  # GitHub Actions CI/CD pipeline
├── config/
│   └── schema.yaml                    # Schema validation rules & drop columns
├── frontend/
│   └── streamlit_app.py               # Optional Streamlit analytics dashboard
├── notebook/
│   └── experiments.ipynb              # EDA, feature engineering & model selection
├── sql/
│   └── clean_churn.sql                # Multi-table relational SQL join query
├── src/
│   ├── cloud_storage/
│   │   └── mongo_storage.py           # MongoDB GridFS model registry client
│   ├── components/
│   │   ├── data_ingestion.py          # MongoDB fetch + SQLite join + train/test split
│   │   ├── data_validation.py         # Schema & data integrity checks
│   │   ├── data_transformation.py     # Feature engineering + sklearn preprocessor
│   │   ├── model_trainer.py           # XGBoost training + optional MLflow logging
│   │   ├── model_evaluation.py        # Champion vs. challenger ROC-AUC check
│   │   └── model_pusher.py            # Uploads accepted model to MongoDB GridFS
│   ├── constants/                     # Locked hyperparameters, thresholds & keys
│   ├── data_access/                   # MongoDB Atlas connection & collection loader
│   ├── entity/                        # Config, Artifact, MyModel & Registry wrappers
│   ├── exception/                     # Custom exception handler with stack trace
│   ├── logger/                        # Timestamped file logger
│   ├── pipeline/
│   │   ├── training_pipeline.py       # End-to-end training orchestrator
│   │   └── prediction_pipeline.py     # Inference mapper & GridFS predictor
│   └── utils/
│       ├── feature_engineering.py     # Domain ratio & service bundle features
│       └── main_utils.py              # YAML, NumPy & pickle serialization helpers
├── app.py                             # FastAPI server + built-in interactive Web UI
├── demo.py                            # CLI runner for full training pipeline
├── Dockerfile                         # Lightweight Python 3.12 serving container
├── requirements.txt                   # Full development & training dependencies


# 🚀 Run Locally

```bash
git clone https://github.com/masudrr72/Telco-Customer-Churn-Prediction
cd Telco-Customer-Churn-Prediction

# Virtual Environment & Dependencies
python -m venv churn
churn\Scripts\activate  # Windows (or source churn/bin/activate for Linux/macOS)
pip install -r requirements.txt && pip install -e .

# Environment Variables (.env)
echo 'MONGODB_URL_KEY="YOUR_MONGODB_ATLAS_CONNECTION_STRING"' > .env
echo 'ADMIN_TOKEN="YOUR_SECRET_ADMIN_TOKEN"' >> .env

# Run Pipeline & Start Server
python demo.py
python app.py
# Web UI: http://localhost:8080 | Docs: http://localhost:8080/docs
# Optional Streamlit: streamlit run frontend/streamlit_app.py
link: https://telco-customer-churn-prediction-masud.streamlit.app/

```

# 🐳 Docker

```bash
docker build -t telco-churn-api .
docker run -p 8080:8080 --env-file .env telco-churn-api
```

# 🔄 CI/CD & API Endpoints

Automated via GitHub Actions (`.github/workflows/ci-cd.yml`) on pushes to `main`.  
**Key Endpoints:** `GET /` (Web UI), `POST /predict` (Inference), `POST /train` (Retraining), `GET /health`, `GET /docs`.

# 👨‍💻 Author & Support

* **Masudur Rahman** (ML & MLOps Enthusiast)  
* 📧 Email: `masudaucb1303@gmail.com` | 💼 LinkedIn: [masudur-rahman-4b91a3327](https://linkedin.com) | 💻 GitHub: [@masudrr72](https://github.com)  
* ⭐ If you found this project useful, please consider giving it a star on GitHub.
