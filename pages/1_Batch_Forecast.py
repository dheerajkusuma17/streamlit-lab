import pandas as pd
import streamlit as st

from src.model_utils import TARGET, load_raw, predict_demand
from src.ui_helpers import require_model

REQUIRED_COLUMNS = ["season", "year", "month", "hour", "holiday", "weekday", "workingday",
                    "weather", "temp", "feel_temp", "humidity", "windspeed"]

st.set_page_config(page_title="Batch Forecast", page_icon="📄", layout="wide")
bundle, metrics = require_model()

st.title("📄 Batch Forecast")
st.write("Upload a CSV with one row per hour you want to forecast. "
         "Not sure of the format? Download the template, edit it, and upload it back.")

@st.cache_data
def make_template():
    return load_raw().drop(columns=TARGET).head(24)

st.download_button("⬇️ Download template CSV (24 example hours)", make_template().to_csv(index=False),
                   file_name="batch_template.csv", mime="text/csv")

uploaded = st.file_uploader("Upload scenarios (CSV)", type=["csv"])
if uploaded is None:
    st.info("Waiting for a CSV file...")
    st.stop()   # nothing below runs until a file is uploaded

# 1. Read and check the file before forecasting (a friendly error instead of a crash)
rows = pd.read_csv(uploaded)
missing = [c for c in REQUIRED_COLUMNS if c not in rows.columns]
if missing:
    st.error(f"The file is missing these columns: {missing}. Download the template to see the format.")
    st.stop()
if rows.empty:
    st.error("The file has no rows.")
    st.stop()

# 2. Forecast every row at once
with st.spinner(f"Forecasting {len(rows)} rows..."):
    rows["forecast"] = predict_demand(bundle, rows[REQUIRED_COLUMNS]).round(0).astype(int)

# 3. Summary numbers, the full table, a chart, and a download button
col1, col2, col3 = st.columns(3)
col1.metric("Rows forecast", f"{len(rows):,}")
col2.metric("Total demand", f"{int(rows['forecast'].sum()):,} rentals")
col3.metric("Highest hour", f"{int(rows['forecast'].max())} bikes/hour")

st.dataframe(rows, hide_index=True)
st.bar_chart(rows["forecast"], y_label="Forecast (bikes/hour)", x_label="Row")

st.download_button("⬇️ Download forecasts (CSV)", rows.to_csv(index=False),
                   file_name="batch_forecast.csv", mime="text/csv")