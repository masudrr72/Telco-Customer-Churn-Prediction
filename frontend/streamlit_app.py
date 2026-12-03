import os
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8080")

st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📡",
    layout="wide",
)

st.title("Telco Customer Churn Prediction")
st.markdown("Predict customer churn risk in real time using an XGBoost MLOps pipeline served via FastAPI and MongoDB GridFS.")

with st.form("churn_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Demographics & Location")
        gender = st.selectbox("Gender", ["Female", "Male"])
        Age = st.slider("Age", min_value=18, max_value=95, value=35)
        SeniorCitizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        Partner = st.selectbox("Partner", ["Yes", "No"])
        Dependents = st.selectbox("Dependents", ["No", "Yes"])
        Number_of_Dependents = st.number_input("Number of Dependents", min_value=0, max_value=10, value=0)
        Population = st.number_input("Area Population", min_value=0, max_value=200000, value=25000)

    with col2:
        st.subheader("Subscribed Services")
        tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
        PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
        MultipleLines = st.selectbox("Multiple Lines", ["No", "Yes"])
        InternetService = st.selectbox("Internet Service", ["Yes", "No"])
        Internet_Type = st.selectbox("Internet Type", ["Fiber Optic", "Cable", "DSL", "No Network"])
        OnlineSecurity = st.selectbox("Online Security", ["No", "Yes"])
        OnlineBackup = st.selectbox("Online Backup", ["No", "Yes"])
        DeviceProtection = st.selectbox("Device Protection", ["No", "Yes"])
        TechSupport = st.selectbox("Tech Support", ["No", "Yes"])

    with col3:
        st.subheader("Streaming & Billing")
        StreamingTV = st.selectbox("Streaming TV", ["Yes", "No"])
        StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No"])
        Streaming_Music = st.selectbox("Streaming Music", ["No", "Yes"])
        Unlimited_Data = st.selectbox("Unlimited Data", ["Yes", "No"])
        Contract = st.selectbox("Contract Type", ["Month-to-Month", "One Year", "Two Year"])
        PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
        PaymentMethod = st.selectbox("Payment Method", ["Bank Withdrawal", "Credit Card", "Mailed Check"])
        MonthlyCharges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=85.5, step=0.5)
        TotalCharges = st.number_input("Total Charges ($)", min_value=0.0, max_value=15000.0, value=1026.0, step=10.0)
        Total_Extra_Data_Charges = st.number_input("Extra Data Charges ($)", min_value=0.0, max_value=1000.0, value=0.0, step=5.0)
        Total_Long_Distance_Charges = st.number_input("Long Distance Charges ($)", min_value=0.0, max_value=5000.0, value=120.0, step=10.0)

    submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

if submitted:
    payload = {
        "gender": gender,
        "Age": int(Age),
        "SeniorCitizen": int(SeniorCitizen),
        "Partner": Partner,
        "Dependents": Dependents,
        "Number_of_Dependents": int(Number_of_Dependents),
        "Population": int(Population),
        "tenure": int(tenure),
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "Internet_Type": Internet_Type,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Streaming_Music": Streaming_Music,
        "Unlimited_Data": Unlimited_Data,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": float(MonthlyCharges),
        "TotalCharges": float(TotalCharges),
        "Total_Extra_Data_Charges": float(Total_Extra_Data_Charges),
        "Total_Long_Distance_Charges": float(Total_Long_Distance_Charges),
    }

    try:
        with st.spinner("Scoring customer profile..."):
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()

        prob_pct = result["churn_probability"] * 100
        pred = result["churn_prediction"]
        risk = result["risk_level"]

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction", "Likely to Churn" if pred == 1 else "Likely to Stay")
        m2.metric("Churn Probability", f"{prob_pct:.2f}%")
        m3.metric("Risk Tier", risk)

        if pred == 1:
            st.error(f"High Churn Alert: Probability ({prob_pct:.2f}%) exceeds threshold ({result['threshold_used']*100:.2f}%).")
        else:
            st.success(f"Retention Expected: Probability ({prob_pct:.2f}%) is below threshold ({result['threshold_used']*100:.2f}%).")

    except Exception as e:
        st.error(f"Failed to connect to FastAPI backend at {API_URL}: {e}")
