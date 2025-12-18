from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path

from src.db_connection import read_table

# --------------------------------------------------
# App & Model Setup
# --------------------------------------------------

app = FastAPI(title="Loan Repayment Prediction API")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "loan_repayment_model.pkl"

model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# Request Schema
# --------------------------------------------------

class PredictionRequest(BaseModel):
    user_id: int
    application_at: str


# --------------------------------------------------
# Health Check (Optional but useful)
# --------------------------------------------------

@app.get("/")
def root():
    return {"status": "Loan Repayment Prediction API is running"}


# --------------------------------------------------
# Prediction Endpoint
# --------------------------------------------------

@app.post("/predict")
def predict_loan(request: PredictionRequest):
    user_id = request.user_id

    # -----------------------------
    # Load required data
    # -----------------------------
    loan_df = read_table("loan_outcomes_predict")
    features = read_table("features")
    events = read_table("events", limit=200000)
    gps = read_table("gps", limit=200000)

    # -----------------------------
    # Validate user exists
    # -----------------------------
    loan_df = loan_df[loan_df["user_id"] == user_id]

    if loan_df.empty:
        return {
            "error": "User not found in loan_outcomes_predict table"
        }

    # -----------------------------
    # Filter user-specific raw data
    # -----------------------------
    features = features[features["user_id"] == user_id]
    events = events[events["user_id"] == user_id]
    gps = gps[gps["user_id"] == user_id]

    # -----------------------------
    # Aggregate Events
    # -----------------------------
    if not events.empty:
        events_agg = events.groupby("user_id").agg(
            total_events=("id", "count"),
            unique_sessions=("session_id", "nunique"),
            unique_screens=("screen_name", "nunique"),
            unique_actions=("action", "nunique"),
            wifi_ratio=("network_type", lambda x: (x == "wifi").mean())
        ).reset_index()
    else:
        events_agg = pd.DataFrame({"user_id": [user_id]})

    # -----------------------------
    # Aggregate GPS
    # -----------------------------
    if not gps.empty:
        gps_agg = gps.groupby("user_id").agg(
            gps_points=("id", "count"),
            avg_accuracy=("accuracy", "mean"),
            avg_speed=("land_speed", "mean"),
            lat_var=("latitude", "var"),
            lon_var=("longitude", "var")
        ).reset_index()
    else:
        gps_agg = pd.DataFrame({"user_id": [user_id]})

    # -----------------------------
    # Merge all features
    # -----------------------------
    df = loan_df.merge(features, on="user_id", how="left")
    df = df.merge(events_agg, on="user_id", how="left")
    df = df.merge(gps_agg, on="user_id", how="left")

    df.fillna(0, inplace=True)

    # -----------------------------
    # Prepare model input
    # -----------------------------
    X = df.drop(columns=["user_id", "application_at"])

    if X.shape[0] == 0:
        return {
            "error": "Insufficient data to generate prediction"
        }

    # -----------------------------
    # Predict
    # -----------------------------
    probability = model.predict_proba(X)[0][1]

    return {
        "user_id": user_id,
        "repayment_probability": round(float(probability), 4)
    }
