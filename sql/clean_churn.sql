DROP TABLE IF EXISTS clean_churn;

CREATE TABLE clean_churn AS
SELECT
    d.Customer_ID AS customerID,
    d.Gender AS gender,
    CAST(d.Age AS INTEGER) AS Age,
    CASE WHEN d.Senior_Citizen = 'Yes' THEN 1 ELSE 0 END AS SeniorCitizen,
    d.Married AS Partner,
    d.Dependents AS Dependents,
    CAST(d.Number_of_Dependents AS INTEGER) AS Number_of_Dependents,
    
    l.City,
    l.Zip_Code,
    CAST(l.Latitude AS REAL) AS Latitude,
    CAST(l.Longitude AS REAL) AS Longitude,
    CAST(COALESCE(p.Population, 0) AS INTEGER) AS Population,
    
    CAST(s.Tenure_in_Months AS INTEGER) AS tenure,
    s.Phone_Service AS PhoneService,
    s.Multiple_Lines AS MultipleLines,
    s.Internet_Service AS InternetService,
    s.Internet_Type,
    s.Online_Security AS OnlineSecurity,
    s.Online_Backup AS OnlineBackup,
    s.Device_Protection_Plan AS DeviceProtection,
    s.Premium_Tech_Support AS TechSupport,
    s.Streaming_TV AS StreamingTV,
    s.Streaming_Movies AS StreamingMovies,
    s.Streaming_Music,
    s.Unlimited_Data,
    s.Contract,
    s.Paperless_Billing AS PaperlessBilling,
    s.Payment_Method AS PaymentMethod,
    CAST(s.Monthly_Charge AS REAL) AS MonthlyCharges,
    CAST(COALESCE(s.Total_Charges, 0.0) AS REAL) AS TotalCharges,
    CAST(s.Total_Extra_Data_Charges AS REAL) AS Total_Extra_Data_Charges,
    CAST(s.Total_Long_Distance_Charges AS REAL) AS Total_Long_Distance_Charges,
    
    -- Target Variable (Data leakage columns like Churn_Score, Churn_Reason, CLTV excluded)
    CAST(st.Churn_Value AS INTEGER) AS Churn

FROM raw_demographics d
INNER JOIN raw_services s ON d.Customer_ID = s.Customer_ID
INNER JOIN raw_status st ON d.Customer_ID = st.Customer_ID
LEFT JOIN raw_location l ON d.Customer_ID = l.Customer_ID
LEFT JOIN raw_population p ON l.Zip_Code = p.Zip_Code
WHERE st.Churn_Value IN (0, 1);
