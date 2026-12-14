# AgentWeather — Rahim Yar Khan

24-hour weather and air-quality forecasting pipeline for **Rahim Yar Khan** (`28.4212, 70.2989`) using OpenWeather, AQICN, Hopsworks, LangGraph, and Streamlit.

## Metrics Forecasted
- AQI
- Temperature (°C)
- Precipitation (mm & rain probability)
- Humidity (%)
- UV Index
- Wind (speed & direction)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Fill in your API keys in `.env` (`OPENWEATHER_API_KEY`, `AQICN_API_TOKEN`, `HOPSWORKS_API_KEY`, `GROQ_API_KEY`).

## Project Structure
- `src/config.py` — city coordinates, metric list, hazard thresholds
- `src/data/` — API ingestion, fusion, and imputation
- `src/features/` — feature engineering and Hopsworks store
- `src/models/` — SARIMAX, Ridge/Random Forest, LSTM, and SHAP
- `src/agents/` — LangGraph Forecast, Alert, Weather Report, and Drift agents
- `app/` — Streamlit dashboard
