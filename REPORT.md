# AgentWeather Project Report

City: Rahim Yar Khan, Pakistan (`28.4212 N, 70.2989 E`, `Asia/Karachi`)
Live Dashboard: https://agentweather-iolv95qtapkgjf5kcppgdq.streamlit.app/
Repository: https://github.com/jackel7/agentweather

## 1. Data sources and how they are merged

Every hour `src/data/ingest.py` calls three free APIs and `src/data/fusion.py` turns them into one hourly UTC row:

- OpenWeatherMap (`/weather` and `/forecast`) gives temperature, humidity, 1h rain, rain probability (`pop`), wind speed, and wind direction.
- AQICN (`/feed/geo`) gives live AQI, PM2.5, PM10, plus station temperature, humidity, and wind speed.
- Open-Meteo (`/v1/forecast`, Archive, and Air Quality APIs) fills in UV index (since OpenWeather's free tier does not include it), acts as a backup weather source, and powers the 90 day historical backfill (`2,160` feature rows and `2,136` target shifted training rows).

Merging rules:
- Fields reported by more than one API (`temperature_c`, `humidity_pct`, `wind_speed_ms`) are averaged across whichever sources responded.
- Single source fields use priority (`aqi`, `pm25`, `pm10` from AQICN; `rain_probability` from OpenWeather; `uv_index` from Open-Meteo; `precipitation_mm` and `wind_direction_deg` from OpenWeather with Open-Meteo as backup).
- Raw JSON from every API is also saved to `weather_raw` in Hopsworks.

## 2. Missing value handling and features

In `src/data/fusion.py`:
- Observations are aligned to an hourly UTC grid.
- Gaps in continuous metrics (`aqi`, `pm25`, `pm10`, `temperature_c`, `humidity_pct`, `uv_index`, `wind_speed_ms`, `wind_direction_deg`) use linear interpolation up to 6 hours, then forward fill and backward fill for edges.
- Missing `precipitation_mm` and `rain_probability` default to `0.0`.
- If a live API call fails for a single hour, we fall back to the latest value in `weather_features`.
- Values are clipped to realistic bounds (`humidity_pct` and `rain_probability` 0 to 100, `wind_direction_deg` mod 360, and non negative bounds for `aqi`, `uv_index`, `precipitation_mm`, and `wind_speed_ms`).

In `src/features/engineering.py`:
- Time features: `hour`, `day`, `month`, `day_of_week`, `hour_sin`, `hour_cos`, `month_sin`, `month_cos`.
- Lag and rolling features per target: `diff_1h`, `diff_3h`, `roll_mean_3h`, `roll_mean_6h`, and `roll_mean_24h` (59 columns total).
- Targets shift observations 24 hours ahead (`target_<metric>`), leaving the newest 24 hours for live forecasting only.

## 3. Quick EDA notes

Looking at the 90 days of hourly Rahim Yar Khan data (`src/eda/analyze.py` and the dashboard EDA tab):
- Temperature and UV index follow clean 24 hour daily cycles, so cyclical hour features and rolling means carry most of the signal.
- AQI moves a lot in winter and spiked over `150` to `360+` several times in December, which helped SARIMAX pick up short term persistence.
- Rain and rain probability were mostly `0.0` during this dry late autumn and winter period, so validation errors on rain are near zero.
- Wind speed and direction change sharply from day to day and are much harder to predict 24 hours ahead.

## 4. Models and validation scores

We trained four models from three families using a chronological 80/20 split (`src/models/baseline.py` and `src/models/train.py`):
- Statistical: `SARIMAX(1,0,1)(1,0,0,24)` with rolling 24 hour block forecasts.
- Classical ML: `Ridge` (with `StandardScaler`) and `RandomForestRegressor` (`100` trees, `max_depth=12`).
- Deep learning: `PyTorch WeatherLSTM` (`24` hour sequence window, hidden size `32`, `15` epochs on CPU).
- Baseline: naive 24 hour persistence (value from 24 hours ago).

Validation RMSE (with R2 in parentheses for the baseline and winning model):

| Metric | 24h Baseline | SARIMAX | Ridge | Random Forest | LSTM | Best Model | Beats Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `aqi` | 20.56 (0.53) | **12.11** (0.84) | 39.20 | 26.55 | 149.38 | `sarimax` | Yes |
| `temperature_c` | 1.23 (0.93) | 1.67 | **1.15** (0.94) | 1.85 | 4.84 | `ridge` | Yes |
| `precipitation_mm` | 0.00 (1.00) | **0.00** (1.00) | 0.0004 | 0.0095 | 0.0291 | `sarimax` | Tie (dry window) |
| `rain_probability` | 0.00 (1.00) | **0.00** (1.00) | 0.85 | 3.02 | 0.23 | `sarimax` | Tie (dry window) |
| `humidity_pct` | **9.53** (0.77) | 12.72 | 10.17 (0.73) | 12.18 | 44.54 | `ridge` | No (close) |
| `uv_index` | 0.1918 (0.97) | 0.4320 | **0.1909** (0.97) | 0.1960 | 0.3486 | `ridge` | Yes |
| `wind_speed_ms` | 4.41 (-0.19) | **4.31** (-0.14) | 7.67 | 4.58 | 6.65 | `sarimax` | Yes |
| `wind_direction_deg` | 113.73 (-0.52) | 108.20 | **103.99** (-0.27) | 121.53 | 112.18 | `ridge` | Yes |

Notes:
- SARIMAX beat the baseline strongly on `aqi` and slightly on `wind_speed_ms`.
- Ridge generalized best on `temperature_c`, `uv_index`, `humidity_pct`, and `wind_direction_deg`.
- LSTM did poorly on large scale targets like `aqi` (`149.38`) because `y` was not standardized before training. Adding target scaling is the next planned improvement.
- All 8 winning models are stored in Hopsworks Model Registry (`agentweather_<metric>` v1). `src/models/registry.py` only uploads a new version when validation RMSE improves.
- `src/models/explain.py` computes SHAP values using `TreeExplainer` on Random Forest and logs the top 10 features per metric to `shap_importance`.

## 5. API failure fallbacks

Since every part of the stack calls a free external API, each layer has a fallback so one outage does not break the pipeline:

- **Weather and AQI APIs (`src/data/ingest.py`, `src/data/fusion.py`)**: each source is fetched inside its own `try/except`, so a timeout or error from one API returns an error dict without stopping the others. `fusion.py` averages whichever sources succeeded, uses Open-Meteo as a backup for weather fields, and falls back to the latest value stored in `weather_features` when a metric is missing (with `0.0` defaults for precipitation, rain probability, and UV).
- **Groq LLM API (`src/agents/graph.py`)**: if the key is missing, the model returns an error, or the response is empty, `_call_groq()` logs the failure to `agent_call_log` and returns a deterministic text template. Both the Alert Agent and Weather Report Agent still produce valid output.
- **Hopsworks API (`src/features/store.py`)**: `read_feature_group()` catches login and read errors and returns an empty DataFrame so the dashboard shows a clean message instead of a traceback if Hopsworks is temporarily unavailable.
- **GitHub Dispatch API (`src/agents/graph.py`)**: if `GITHUB_TOKEN` is missing or dispatch fails, the Drift Agent records the exact status (`retrain_recommended_no_github_token` or `retrain_dispatch_failed_<code>`) in `drift_log` instead of crashing.

## 6. Mistakes and issues we hit, and what we did

1. **Hopsworks 5.x Delta error**: Hopsworks 5.3.1 defaulted to `DELTA`, which failed because `deltalake` was not installed. Switched to `time_travel_format="HUDI"` in `src/features/store.py`.
2. **Missing Kafka package**: Inserts failed without `confluent-kafka`. Changed `requirements.txt` to `hopsworks[python]>=4.1.0`.
3. **Wrong project name in GitHub Actions**: The first CI run failed with 404 because the workflow used `agentweather` instead of `agentweather_AliNaeem`. Fixed in `ingest.yml` and `src/config.py`.
4. **Schema mismatch (`bigint` vs `double`)**: Backfill created `aqi` and `humidity_pct` as `bigint` from integer Open-Meteo data, while live averaging produced floats. Added `_align_schema()` in `src/features/store.py` to cast columns before insert.
5. **Overlapping Spark jobs on free tier**: Blocking `wait=True` inserts across many log tables caused slow runs and occasional `JobExecutionException` errors. Reused one Hopsworks session in `store.py` and switched log tables and `weather_raw` to `wait=False`.
6. **Streamlit Cloud secret caching**: Editing secrets without a reboot left old `config.py` values in memory. Updated `store.py` and `streamlit_app.py` to read `st.secrets` into `os.environ`, strip spaces, and fall back to default login.
7. **Groq model 404 error**: `llama-3.3-70b-versatile` returned `404 model_not_found` on this Groq account. Checked available models via `client.models.list()` and switched to `openai/gpt-oss-20b` with `max_tokens=1000`.

## 7. Live agent runs, drift, and LLM logs (up to Dec 30)

After running live on GitHub Actions from Dec 20 to Dec 30:
- `weather_features`: `2,191` rows stored.
- `forecast_ledger`: `184` forecast rows across 23 hourly runs.
- `weather_alerts`: `16` real alerts triggered (mostly AQI spikes and high humidity), each with guidance for `general_public`, `sensitive_groups`, and `outdoor_workers`.
- `weather_reports`: `11` news style reports generated (daily or after new alerts).
- `agent_call_log`: `29` LLM calls logged (`18` success at `343` to `798` ms latency, and `11` failed from the earlier `404` model issue before switching to `openai/gpt-oss-20b`). Every failed call used the fallback template, so zero hourly runs crashed.
- `drift_log`: `56` data drift checks logged (`34` normal, `22` drifted). AQI, temperature, and wind direction crossed the `0.35` KS threshold and automatically dispatched retraining (`retrain_triggered`). Model drift rows had not matched yet because GitHub's hourly cron sometimes lands 1 hour off from the exact forecast target timestamp; switching that join to `merge_asof` is on the upcoming improvement list.
- Unit tests (`tests/test_data.py`, `tests/test_agents.py`): `7/7` passing with `pytest`.
