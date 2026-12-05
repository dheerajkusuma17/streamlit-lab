from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]   # the project folder


def open_page(relative_path):
    at = AppTest.from_file(str(ROOT / relative_path), default_timeout=60)
    at.run()
    assert not at.exception, f"Page crashed: {at.exception}"
    return at


def get_by_label(widgets, label):
    return next(w for w in widgets if w.label == label)


def test_dashboard_shows_forecast():
    at = open_page("Dashboard.py")
    assert at.title[0].value == "🚲 Bike Demand Planner"
    labels = [m.label for m in at.metric]
    assert "Peak hour" in labels and "Total for the day" in labels   # the 3 headline numbers are shown


def test_saturday_is_not_a_working_day():
    at = open_page("Dashboard.py")
    get_by_label(at.selectbox, "Day of week").set_value(6).run()   # 6 = Saturday
    assert "weekend / holiday" in at.caption[0].value


def test_save_scenario_adds_to_history():
    at = open_page("Dashboard.py")
    save_button = next(b for b in at.button if "Save this scenario" in b.label)
    save_button.click().run()
    assert len(at.session_state["history"]) == 1


def test_batch_page_waits_for_upload():
    at = open_page("pages/1_Batch_Forecast.py")
    assert any("Waiting for a CSV file" in i.value for i in at.info)


def test_performance_page_shows_scores():
    at = open_page("pages/2_Model_Performance.py")
    labels = [m.label for m in at.metric]
    assert labels == ["WAPE", "RMSE", "MAE", "Bias"]