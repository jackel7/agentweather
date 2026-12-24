import json
from datetime import datetime, timezone
import pandas as pd
from src.config import TARGET_METRICS
from src.data.fusion import fuse_live_sources
from src.data.ingest import fetch_all_sources
from src.features.engineering import build_features
from src.features.store import read_feature_group, upsert_feature_group


def _raw_payload_row(sources: dict, ts: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "timestamp": ts,
            "openweather_json": json.dumps(sources.get("openweather", {}), default=str),
            "aqicn_json": json.dumps(sources.get("aqicn", {}), default=str),
            "open_meteo_json": json.dumps(sources.get("open_meteo", {}), default=str),
        }
    ])


def run_hourly_ingestion(push_to_hopsworks: bool = True) -> pd.DataFrame:
    sources = fetch_all_sources()
    history_df = read_feature_group("weather_features") if push_to_hopsworks else pd.DataFrame()

    if not history_df.empty:
        history_df["timestamp"] = pd.to_datetime(history_df["timestamp"], utc=True)
        history_df = history_df.sort_values("timestamp").tail(48).reset_index(drop=True)

    fused = fuse_live_sources(sources, history_df=history_df if not history_df.empty else None)
    ts = pd.Timestamp(fused["timestamp"]).tz_convert("UTC") if pd.Timestamp(fused["timestamp"]).tzinfo else pd.Timestamp(fused["timestamp"], tz="UTC")
    fused["timestamp"] = ts

    base_cols = ["timestamp", "pm25", "pm10"] + TARGET_METRICS
    new_row = pd.DataFrame([{k: fused.get(k) for k in base_cols}])

    if not history_df.empty:
        existing_cols = [c for c in base_cols if c in history_df.columns]
        combined = pd.concat([history_df[existing_cols], new_row], ignore_index=True)
        combined = combined.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    else:
        combined = new_row

    featured_all = build_features(combined)
    latest_row = featured_all.sort_values("timestamp").tail(1).reset_index(drop=True)

    if push_to_hopsworks:
        raw_df = _raw_payload_row(sources, ts)
        upsert_feature_group(raw_df, name="weather_raw", description="Hourly raw API observations", wait=False)
        upsert_feature_group(latest_row, name="weather_features", description="Hourly fused and engineered weather/AQI features")

    return latest_row


if __name__ == "__main__":
    row = run_hourly_ingestion(push_to_hopsworks=True)
    ts_str = row.iloc[0]["timestamp"] if not row.empty else datetime.now(timezone.utc)
    print(f"Hourly ingestion complete for {ts_str}")
