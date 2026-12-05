import pandas as pd

from src.model_utils import (find_missing_columns, forecast_scores, load_metrics, load_model_bundle,
                             load_raw, make_features, predict_demand)

ONE_HOUR = {
    "season": "summer", "year": 1, "month": 7, "hour": 17, "holiday": False, "weekday": 3,
    "workingday": True, "weather": "rain", "temp": 24.0, "feel_temp": 24.0,
    "humidity": 0.55, "windspeed": 12.0,
}


def test_data_loads_with_expected_shape():
    assert load_raw().shape == (17379, 13)


def test_single_row_gets_all_training_columns_in_order():
    bundle = load_model_bundle()
    X = make_features(pd.DataFrame([ONE_HOUR]), bundle["feature_columns"])
    assert list(X.columns) == bundle["feature_columns"]   
    assert X["weather_rain"].iloc[0] == 1                   
    assert X["weather_clear"].iloc[0] == 0                  


def test_forecast_scores_on_known_numbers():
    scores = forecast_scores([100, 100], [90, 110])
    assert scores["mae"] == 10
    assert scores["rmse"] == 10
    assert scores["wape"] == 0.1    
    assert scores["bias"] == 0      


def test_predictions_are_never_negative():
    bundle = load_model_bundle()
    quiet_night = pd.DataFrame([{**ONE_HOUR, "hour": h, "weather": "heavy_rain", "temp": 1.0}
                                for h in range(24)])
    forecasts = predict_demand(bundle, quiet_night)
    assert len(forecasts) == 24
    assert (forecasts >= 0).all()


def test_find_missing_columns_flags_a_bad_upload():
    good = pd.DataFrame([ONE_HOUR])
    bad = good.drop(columns=["temp"])
    assert find_missing_columns(good) == []
    assert find_missing_columns(bad) == ["temp"]


def test_trained_model_meets_quality_bar():
    metrics = load_metrics()
    assert metrics["wape"] <= 0.25
    assert metrics["test_hours"] == 3476