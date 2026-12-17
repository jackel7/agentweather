from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
from src.config import CITY
from src.data.fusion import impute_timeseries
from src.features.engineering import build_features, create_shifted_targets
from src.features.store import upsert_feature_group


def fetch_historical_weather(days: int = 90, lat: float = CITY.lat, lon: float = CITY.lon) -> pd.DataFrame:
    end_date = (datetime.now(timezone.utc) - timedelta(days=1)).date()
    start_date = end_date - timedelta(days=days)

    resp = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m",
            "timezone": "UTC",
        },
        timeout=30,
    )
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"], utc=True),
        "temperature_c": hourly["temperature_2m"],
        "humidity_pct": hourly["relative_humidity_2m"],
        "precipitation_mm": hourly["precipitation"],
        "wind_speed_ms": hourly["wind_speed_10m"],
        "wind_direction_deg": hourly["wind_direction_10m"],
    })
    df["rain_probability"] = (df["precipitation_mm"].fillna(0.0) > 0.0).astype(float) * 80.0
    return df


def fetch_historical_air_quality(days: int = 90, lat: float = CITY.lat, lon: float = CITY.lon) -> pd.DataFrame:
    resp = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": lat,
            "longitude": lon,
            "past_days": min(days, 92),
            "forecast_days": 1,
            "hourly": "pm2_5,pm10,us_aqi,uv_index",
            "timezone": "UTC",
        },
        timeout=30,
    )
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})
    return pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"], utc=True),
        "pm25": hourly["pm2_5"],
        "pm10": hourly["pm10"],
        "aqi": hourly["us_aqi"],
        "uv_index": hourly["uv_index"],
    })


def run_backfill(days: int = 90, push_to_hopsworks: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    weather_df = fetch_historical_weather(days=days)
    aq_df = fetch_historical_air_quality(days=days)

    merged = pd.merge(weather_df, aq_df, on="timestamp", how="inner")
    imputed = impute_timeseries(merged)
    featured = build_features(imputed)
    train_df, latest_df = create_shifted_targets(featured)

    if push_to_hopsworks:
        upsert_feature_group(featured, name="weather_features", description="Hourly fused and engineered weather/AQI features")
        upsert_feature_group(train_df, name="weather_training", description="Training dataset with 24h shifted targets")

    return train_df, latest_df


if __name__ == "__main__":
    train_df, latest_df = run_backfill(days=90, push_to_hopsworks=True)
    print(f"Backfill complete: train={len(train_df)} rows, latest_inference={len(latest_df)} rows")
