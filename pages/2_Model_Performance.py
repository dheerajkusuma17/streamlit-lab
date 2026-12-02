import pandas as pd
import streamlit as st

from src.model_utils import TEST_FORECAST_PATH
from src.ui_helpers import require_model

st.set_page_config(page_title="Model Performance", page_icon="📊", layout="wide")
bundle, metrics = require_model()

st.title("📊 Model Performance")
st.caption(f"{metrics['model']} · trained on the first {metrics['train_hours']:,} hours, "
           f"tested on the next {metrics['test_hours']:,} hours (time-based split: past → future)")

col1, col2, col3, col4 = st.columns(4)
col1.metric("WAPE", f"{metrics['wape']:.1%}", help="Total error as a share of total demand")
col2.metric("RMSE", f"{metrics['rmse']:.1f}", help="Typical error size; punishes big misses")
col3.metric("MAE", f"{metrics['mae']:.1f} bikes/hour", help="Average error per hour")
col4.metric("Bias", f"{metrics['bias']:+.1%}", help="+ = over-forecasting, - = under-forecasting")
if metrics["bias"] < 0:
    st.warning("The model slightly UNDER-forecasts overall. A safety buffer on the main page helps cover this.")

@st.cache_data
def load_test_results():
    return pd.read_csv(TEST_FORECAST_PATH)


results = load_test_results()

days = st.slider("Days to show (end of the test period)", 1, 30, 7)
recent = results.tail(days * 24).reset_index(drop=True)
st.subheader(f"Actual vs forecast: last {days} day(s)")
st.line_chart(recent.rename(columns={"actual_demand": "Actual", "forecast": "Forecast"}),
              x_label="Hour", y_label="Bikes per hour")

results["error"] = results["forecast"] - results["actual_demand"]
st.subheader("10 biggest misses in the test period")
worst = results.reindex(results["error"].abs().sort_values(ascending=False).index).head(10)
st.dataframe(worst, hide_index=True)