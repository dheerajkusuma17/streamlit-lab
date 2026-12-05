import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]               # the streamlit-lab folder
DATA_PATH = PROJECT_ROOT / "data" / "bike_demand_hourly.csv"      # input data
MODEL_PATH = PROJECT_ROOT / "model" / "demand_model.joblib"       # trained model + its column list
METRICS_PATH = PROJECT_ROOT / "model" / "metrics.json"            # scores + input ranges for the sliders
TEST_FORECAST_PATH = PROJECT_ROOT / "model" / "test_forecast.csv" # actual vs forecast, for the chart page

TARGET = "count"
INPUT_COLUMNS = ["season", "year", "month", "hour", "holiday", "weekday", "workingday",
                 "weather", "temp", "feel_temp", "humidity", "windspeed"]
TEST_SHARE = 0.2

def load_raw():
    return pd.read_csv(DATA_PATH)

def make_features(df, feature_columns = None):
    X = df.drop(columns=[TARGET], errors="ignore")
    text_columns = X.select_dtypes(include=["object", "string", "bool", "category"]).columns.tolist()
    X = pd.get_dummies(X, columns=text_columns, dtype=int)
    if feature_columns is not None:
        X = X.reindex(columns=feature_columns, fill_value=0)
    return X.astype(float)

def forecast_scores(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    return {
        "rmse": round(float(np.sqrt(np.mean((actual - forecast) ** 2))), 2),
        "mae": round(float(np.mean(np.abs(actual - forecast))), 2),
        "wape": round(float(np.abs(actual - forecast).sum() / actual.sum()), 4),
        "bias": round(float((forecast.sum() - actual.sum()) / actual.sum()), 4),
    }


def load_model_bundle():
    return joblib.load(MODEL_PATH)


def load_metrics():
    return json.loads(METRICS_PATH.read_text())


def predict_demand(bundle, raw_rows):
    X = make_features(raw_rows, bundle["feature_columns"])
    return np.clip(bundle["model"].predict(X), 0, None)


def find_missing_columns(df):
    return [c for c in INPUT_COLUMNS if c not in df.columns]