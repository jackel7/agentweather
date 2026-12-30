# AgentWeather (Rahim Yar Khan)

Live Dashboard: https://agentweather-iolv95qtapkgjf5kcppgdq.streamlit.app/
Project Report: [REPORT.md](REPORT.md)

## What this project does

AgentWeather predicts weather and air quality for Rahim Yar Khan (`28.4212 N, 70.2989 E`, `Asia/Karachi`) 24 hours ahead. It fetches hourly data from free APIs, cleans and stores features in Hopsworks, trains four ML models, and runs a LangGraph agent workflow on top to write hazard alerts, generate a news style weather report, and watch for drift. Everything shows up on a public Streamlit dashboard.

## What gets predicted

All six metrics are forecasted 24 hours ahead:

- AQI
- Temperature (C)
- Precipitation (mm and rain probability %)
- Humidity (%)
- UV Index
- Wind (speed m/s and direction degrees)

## Tools used

- Python 3.12
- OpenWeather, AQICN, and Open-Meteo APIs
- Hopsworks (Feature Store and Model Registry)
- statsmodels (SARIMAX), scikit-learn (Ridge and Random Forest), PyTorch (LSTM)
- SHAP (TreeExplainer)
- LangGraph and Groq API (`openai/gpt-oss-20b`) with fallback templates
- GitHub Actions for hourly ingestion and daily or drift triggered training
- Streamlit Community Cloud and Plotly for the dashboard

## How the pipeline works

1. **Hourly ingestion (`src/features/hourly_pipeline.py`)**
   Pulls live readings from OpenWeather, AQICN, and Open-Meteo. Raw JSON payloads go into `weather_raw` in Hopsworks. Overlapping fields get averaged, single source fields follow priority rules, missing values are filled, and time plus rolling features are saved to `weather_features`.

2. **Historical backfill (`src/features/backfill.py`)**
   Fetches 90 days of hourly history for Rahim Yar Khan from Open-Meteo Archive and Air Quality APIs, builds the same features, and shifts targets 24 hours ahead into `weather_training`. The newest 24 hours have no targets yet so they are used for forecasting only.

3. **Training and registry (`src/models/pipeline.py`, `src/models/train.py`)**
   Uses a chronological 80/20 split. Trains SARIMAX, Ridge, Random Forest, and a PyTorch LSTM for each target and compares them against the 24 hour naive baseline using RMSE, MAE, and R2. Models are saved to Hopsworks Model Registry and only replaced if validation RMSE improves. Top 10 SHAP features per metric are written to `shap_importance`.

4. **LangGraph agents (`src/agents/graph.py`)**
   Four nodes run in one graph and share state through `forecast_ledger`:
   - Forecast Agent loads the latest features and registered models, predicts 24 hours ahead, and saves to `forecast_ledger`.
   - Alert Agent checks fixed hazard thresholds for all six metrics and writes advice for the general public, sensitive groups, and outdoor workers using Groq with a simple fallback if the API fails.
   - Weather Report Agent runs once a day or when a new alert fires, writes a short news style report using Groq with fallback, and saves to `weather_reports`.
   - Drift Agent runs KS tests for data drift and RMSE checks for model drift, saves events to `drift_log`, and dispatches the training workflow on GitHub when drift crosses the threshold.

5. **GitHub Actions (`.github/workflows/`)**
   - `ingest.yml` runs every hour (`0 * * * *`) for ingestion and the four agents.
   - `train.yml` runs daily (`30 0 * * *`) and on `workflow_dispatch` when drift triggers retraining.

6. **Dashboard (`app/streamlit_app.py`)**
   Has four tabs: Weather Report & 24h Forecast, Agent Activity & Alerts, EDA & SHAP Explainability, and Drift & LLM Monitoring (including failed calls).

## Folder layout

```text
agentweather/
├── .github/workflows/
│   ├── ingest.yml
│   └── train.yml
├── app/
│   └── streamlit_app.py
├── src/
│   ├── config.py
│   ├── data/
│   │   ├── ingest.py
│   │   └── fusion.py
│   ├── features/
│   │   ├── engineering.py
│   │   ├── store.py
│   │   ├── backfill.py
│   │   └── hourly_pipeline.py
│   ├── eda/
│   │   └── analyze.py
│   ├── models/
│   │   ├── baseline.py
│   │   ├── train.py
│   │   ├── registry.py
│   │   ├── explain.py
│   │   └── pipeline.py
│   └── agents/
│       ├── logging_store.py
│       └── graph.py
├── tests/
│   ├── test_data.py
│   └── test_agents.py
├── REPORT.md
└── requirements.txt
```

## Running locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env` with your keys:
- `OPENWEATHER_API_KEY`
- `AQICN_API_TOKEN`
- `HOPSWORKS_API_KEY`
- `HOPSWORKS_PROJECT_NAME`
- `GROQ_API_KEY`

Commands:

```bash
pytest -v
python -m src.features.backfill
python -m src.features.hourly_pipeline
python -m src.models.pipeline
python -m src.agents.graph
streamlit run app/streamlit_app.py
```
