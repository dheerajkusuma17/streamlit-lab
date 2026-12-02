import json

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.model_utils import (METRICS_PATH, MODEL_PATH, TARGET, TEST_FORECAST_PATH, TEST_SHARE,
                             forecast_scores, load_raw, make_features)


def main():
    df = load_raw()
    cut = int(len(df) * (1 - TEST_SHARE))
    train, test = df.iloc[:cut], df.iloc[cut:]

    X_train = make_features(train)
    feature_columns = list(X_train.columns)
    X_test = make_features(test, feature_columns)

    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, random_state=42)
    model.fit(X_train, train[TARGET])

    forecast = model.predict(X_test).clip(min=0)
    scores = forecast_scores(test[TARGET], forecast)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "feature_columns": feature_columns}, MODEL_PATH)

    ranges = {col: [float(df[col].min()), float(df[col].max())]
              for col in ["temp", "humidity", "windspeed"]}
    metrics = {"model": "HistGradientBoostingRegressor", "train_hours": len(train),
               "test_hours": len(test), **scores, "ranges": ranges}
    METRICS_PATH.write_text(json.dumps(metrics, indent=4))

    pd.DataFrame({"actual_demand": test[TARGET].values,
                  "forecast": forecast.round(0)}).to_csv(TEST_FORECAST_PATH, index=False)

    print(f"Trained on {len(train)} hours, tested on {len(test)} hours")
    print(f"WAPE={scores['wape']:.1%}  RMSE={scores['rmse']}  MAE={scores['mae']}  Bias={scores['bias']:+.1%}")
    print(f"Saved: {MODEL_PATH.name}, {METRICS_PATH.name}, {TEST_FORECAST_PATH.name}")


if __name__ == "__main__":
    main()