import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Internet_Type"] = df["Internet_Type"].fillna("No Network")

    addon_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "Streaming_Music"
    ]
    df["num_addons"] = sum((df[col] == "Yes").astype(int) for col in addon_cols)
    df["avg_monthly_spend"] = df["TotalCharges"] / (df["tenure"] + 1)
    df["is_autopay"] = df["PaymentMethod"].isin(
        ["Bank Withdrawal", "Credit Card", "Bank transfer (automatic)", "Credit card (automatic)"]
    ).astype(int)
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"]
    ).astype(str)

    return df
