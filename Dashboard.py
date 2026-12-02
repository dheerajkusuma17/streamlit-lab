import pandas as pd
import streamlit as st

from src.model_utils import predict_demand
from src.ui_helpers import require_model

# ---------- Choices shown in the sidebar ----------
SEASONS = ["spring", "summer", "fall", "winter"]
WEATHER = {"clear": "☀️ Clear", "misty": "🌫️ Misty", "rain": "🌧️ Light rain", "heavy_rain": "⛈️ Heavy rain"}

WEEKDAYS = {0: "Sunday", 1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday", 6: "Saturday"}


def build_day(conditions):
    """Make 24 rows (hours 0-23) that share the same day conditions, so we can forecast the whole day."""
    rows = [{**conditions, "hour": h} for h in range(24)]
    columns = ["season", "year", "month", "hour", "holiday", "weekday", "workingday",
               "weather", "temp", "feel_temp", "humidity", "windspeed"]
    return pd.DataFrame(rows)[columns]   # same column order as the training data

def main():
    st.set_page_config(page_title="Bike Demand Planner", page_icon="🚲", layout="wide")
    bundle, metrics = require_model()

    if "history" not in st.session_state:
        st.session_state["history"] = []

    with st.sidebar:
        st.success(f"Model loaded ✅  (test WAPE {metrics['wape']:.1%})")
        st.header("Day conditions")

        season = st.selectbox("Season", SEASONS, index=1)
        year = st.selectbox("Year", [2011, 2012], index=1)
        month = st.slider("Month", 1, 12, 7)
        weekday = st.selectbox("Day of week", list(WEEKDAYS), index=3, format_func=WEEKDAYS.get)
        holiday = st.toggle("Public holiday", value=False)
        weather = st.selectbox("Weather", list(WEATHER), format_func=WEATHER.get)

        t_min, t_max = metrics["ranges"]["temp"]
        temp = st.slider("Temperature (°C)", float(round(t_min)), float(round(t_max)), 24.0, 0.5)
        humidity = st.slider("Humidity (%)", 0, 100, 55)
        w_min, w_max = metrics["ranges"]["windspeed"]
        windspeed = st.slider("Wind speed (km/h)", float(round(w_min)), float(round(w_max)), 12.0, 0.5)

        st.header("Planning")
        hour = st.slider("Hour to check", 0, 23, 17, help="0 = midnight, 17 = 5 pm")
        buffer_pct = st.slider("Safety buffer (%)", 0, 50, 10,
                               help="Extra bikes on top of the peak forecast, like safety stock")

    workingday = (1 <= weekday <= 5) and not holiday
    conditions = {
        "season": season, "year": year - 2011, "month": month, "holiday": holiday,
        "weekday": weekday, "workingday": workingday, "weather": weather,
        "temp": temp, "feel_temp": temp,      # assume "feels like" = actual temperature
        "humidity": humidity / 100,          # the model was trained on humidity as 0-1
        "windspeed": windspeed,
    }

    day = build_day(conditions)
    day["forecast"] = predict_demand(bundle, day).round(0).astype(int)
    peak_row = day.loc[day["forecast"].idxmax()]
    plan_for = int(round(peak_row["forecast"] * (1 + buffer_pct / 100)))

    st.title("🚲 Bike Demand Planner")
    st.caption(f"{WEEKDAYS[weekday]}, month {month}, {year} · {WEATHER[weather]} · {temp:.1f} °C · "
               f"{'working day' if workingday else 'weekend / holiday'}")

    col1, col2, col3 = st.columns(3)
    col1.metric(f"Forecast at {hour:02d}:00", f"{int(day.loc[hour, 'forecast'])} bikes/hour")
    col2.metric("Peak hour", f"{int(peak_row['hour']):02d}:00", f"{int(peak_row['forecast'])} bikes/hour",
                delta_color="off")
    col3.metric("Total for the day", f"{int(day['forecast'].sum()):,} rentals")

    st.info(f"📦 Plan for **{plan_for} bikes** available at the peak "
            f"({int(peak_row['forecast'])} forecast + {buffer_pct}% safety buffer).")

    st.subheader("24-hour demand curve")
    st.line_chart(day.set_index("hour")[["forecast"]].rename(columns={"forecast": "Forecast (bikes/hour)"}))

    st.subheader("Scenario history")
    if st.button("➕ Save this scenario"):
        st.session_state["history"].append({
            "day": WEEKDAYS[weekday], "month": month, "weather": weather, "temp_c": temp,
            "holiday": holiday, "hour": hour, "forecast_at_hour": int(day.loc[hour, "forecast"]),
            "peak_hour": int(peak_row["hour"]), "peak_forecast": int(peak_row["forecast"]),
            "plan_for_bikes": plan_for, "day_total": int(day["forecast"].sum()),
        })
        st.toast("Scenario saved", icon="✅")

    if st.session_state["history"]:
        history = pd.DataFrame(st.session_state["history"])
        st.dataframe(history, hide_index=True)
        left, right = st.columns(2)
        left.download_button("⬇️ Download history (CSV)", history.to_csv(index=False),
                             file_name="scenario_history.csv", mime="text/csv")
        if right.button("🗑️ Clear history"):
            st.session_state["history"] = []
            st.rerun()   # redraw the page straight away
    else:
        st.caption("No saved scenarios yet. Change the conditions and click **Save this scenario** to compare.")


main()