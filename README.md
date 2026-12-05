# Streamlit Lab (Modified): Bike Demand Planning Dashboard

A modified version of `Labs/API_Labs/Streamlit_Labs` from the Northeastern MLOps course
([raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps)).

**Streamlit** turns a Python script into an interactive web dashboard (sliders, charts, tables, buttons),
with no HTML or JavaScript. This project is a **3-page demand-planning dashboard** that forecasts
hourly bike-rental demand, so a planner can see the demand curve for any day and how many bikes to have ready.

## What I changed from the original lab

### Dashboard code (the lab's core concept)

| Area | Original (`src/Dashboard.py`) | My version |
|---|---|---|
| Purpose | Predict an Iris flower type | **Plan bike supply**: forecast demand for a chosen day |
| Where the model lives | Separate FastAPI server from another lab (breaks if that lab or server is missing) | Self-contained: the app loads its own model, **cached once** with `st.cache_resource` (`src/ui_helpers.py`) |
| Health check | Pings the FastAPI backend (and has a bug: the warning is nested inside `st.success`) | Checks the model file exists; shows a clear "run `python train.py`" message and stops (`st.stop()`) |
| Inputs | 4 number sliders | Planner-friendly controls: season, year, month, day of week (named), holiday toggle, weather (labelled), temperature, humidity %, wind, hour to check, **safety buffer %** |
| Input logic | None | "Working day" is **calculated** (Mon–Fri and not a holiday), so impossible combinations can't be entered; units converted for the model (humidity % → 0–1, year → 0/1) |
| Output | One line of text | 3 headline metrics (forecast at the chosen hour, **peak hour**, **day total**), a **"plan for N bikes"** box (peak + safety buffer), and a **24-hour demand curve** chart |
| Memory | None | **Scenario history** in `st.session_state`: save scenarios, compare them in a table, download as CSV, clear |
| File upload | One prediction from a special JSON file | **Batch Forecast page**: upload a CSV with any number of rows, column check with a friendly error, a template download, summary metrics, chart, and results download |
| Pages | 1 | **3 pages** using Streamlit's `pages/` folder: Dashboard, Batch Forecast, Model Performance |
| Trust / transparency | None | **Model Performance page**: WAPE, RMSE, MAE, bias (with hover help), a bias warning, an actual-vs-forecast chart with a days slider, and the 10 biggest misses |
| Consistency | n/a | Shared `src/model_utils.py` used by **both** training and every page, so inputs are prepared exactly as in training (same columns, same order) |
| Testing | None | **11 automated tests** (unit + Streamlit `AppTest` page tests) run locally and by **GitHub Actions** on every push |

### Dataset and model

| Area | Original | My version |
|---|---|---|
| Dataset | Iris flowers | **Bike Sharing Demand** (OpenML v2): 17,379 hours of real rentals, 2011–2012 (`data/bike_demand_hourly.csv`) |
| Problem | Classification (3 flower types) | **Demand forecasting** (regression): bikes rented per hour |
| Model | Iris classifier from the FastAPI lab | **HistGradientBoostingRegressor**, trained by this repo's own `train.py` |
| Split | n/a | **Time-based**: first 80% of hours to train, last 20% as the "future" test period |

## Results

On the 3,476 test hours the model never saw:

| WAPE | RMSE | MAE | Bias |
|---|---|---|---|
| **16.1%** | 62.37 | 40.11 bikes/hour | −4.1% (slight under-forecast) |

**Known limitation:** "Heavy rain" barely changes the forecast. Heavy rain appears in only a handful of hours in the data,
so the model never learned its effect. Planners should treat heavy-rain forecasts with caution.

## Project structure

```
Dashboard.py                    <- page 1: the planner (sidebar inputs, metrics, 24-hour curve, history)
pages/1_Batch_Forecast.py       <- page 2: upload a CSV, forecast every row, download
pages/2_Model_Performance.py    <- page 3: scores, actual vs forecast chart, biggest misses
src/model_utils.py              <- shared: paths, feature preparation, scores, predict
src/ui_helpers.py               <- shared Streamlit helpers: cached model loading, "model missing" check
train.py                        <- trains the model and saves it + metrics + test results to model/
data/bike_demand_hourly.csv     <- input data
assets/                         <- screenshots for this README
requirements.txt
```

## What you need to install

1. **Python 3.11** (3.11.4 tested): https://www.python.org/downloads/
   On Windows, tick **"Add python.exe to PATH"** during install.
2. **Git**: https://git-scm.com/downloads

Check in a terminal (PowerShell on Windows):
```
python --version
git --version
```

## Setup

```
git clone https://github.com/dheerajkusuma17/streamlit-lab.git
cd streamlit-lab
python -m venv venv
venv\Scripts\activate              # macOS/Linux: source venv/bin/activate
python -m pip install -r requirements.txt
```
If PowerShell says "running scripts is disabled", run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`,
type `Y`, and activate again.

## How to run

### 1. Train the model
```
python train.py
```
**Success looks like:**
```
Trained on 13903 hours, tested on 3476 hours
WAPE=16.1%  RMSE=62.37  MAE=40.11  Bias=-4.1%
Saved: demand_model.joblib, metrics.json, test_forecast.csv
```

### 2. Start the dashboard
```
streamlit run Dashboard.py
```
Your browser opens **http://localhost:8501**. Stop the app with **Ctrl + C** in the terminal.

### What a successful run looks like
- **Dashboard:** a green "Model loaded ✅ (test WAPE 16.1%)" box in the sidebar, 3 headline numbers, a blue
  "Plan for N bikes" box, and a 24-hour demand curve. Try:
  - switching **Day of week** from Monday to Saturday: the morning and evening commuter peaks flatten
    (for example, Monday peak 694 vs Saturday peak 542 bikes/hour in July 2012, heavy rain, 24 °C)
  - clicking **Save this scenario** a few times to build a comparison table, then **Download history (CSV)**
- **Batch Forecast:** click **Download template CSV**, upload that file, and you get 24 forecasts, summary numbers,
  a bar chart, and a download button. Upload a file with a column removed, and a red message names the missing column.
- **Model Performance:** WAPE 16.1%, RMSE 62.4, MAE 40.1, bias −4.1% with a warning, an actual-vs-forecast chart,
  and the 10 biggest misses.

## Tests

11 automated tests (pytest), also run automatically by GitHub Actions on every push (`.github/workflows/tests.yml`):

| File | What it checks |
|---|---|
| `tests/test_model_utils.py` (6 tests) | Data shape; a single dashboard row gets all training columns in the right order; scores on known numbers; forecasts never negative; missing-column check; saved model meets the quality bar (WAPE ≤ 25%) |
| `tests/test_dashboard.py` (5 tests) | Uses Streamlit's **AppTest** to run each page without a browser: the dashboard shows its metrics; choosing Saturday switches to "weekend / holiday"; clicking **Save this scenario** stores a row in session state; the Batch page waits for an upload; the Performance page shows all 4 scores |

Run them:
```
python -m pytest -v
```
**Success looks like:** `11 passed`.

![Tests passed](assets/tests_passed.png)

## Screenshots

**Dashboard:** forecast, peak, safety-buffer plan, 24-hour curve, scenario history
![Dashboard](assets/dashboard.png)

**Batch Forecast:** CSV upload → forecasts for every row
![Batch forecast](assets/batch_forecast.png)

**Model Performance:** scores and actual vs forecast
![Model performance](assets/model_performance.png)

## Troubleshooting

| Problem | Fix |
|---|---|
| Red "Model not found" message | Run `python train.py`, then refresh the page |
| `streamlit` is not recognized | Activate the virtual environment first (`venv\Scripts\activate`) |
| New pages don't appear in the sidebar | The files must be inside the `pages/` folder. Restart with `streamlit run Dashboard.py` |
| `TypeError ... x_label` in a chart | Streamlit is too old. Run `python -m pip install -U "streamlit>=1.36"` |
| Port 8501 already in use | Run `streamlit run Dashboard.py --server.port 8502` |
