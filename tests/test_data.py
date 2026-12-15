from datetime import datetime, timezone
import pandas as pd
from src.data.fusion import fuse_live_sources, impute_timeseries


def test_fuse_live_sources_averages_overlapping_metrics():
    ts = datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc)
    sources = {
        "openweather": {
            "timestamp": ts,
            "temperature_c": 20.0,
            "humidity_pct": 60.0,
            "precipitation_mm": 0.5,
            "rain_probability": 40.0,
            "wind_speed_ms": 3.0,
            "wind_direction_deg": 180.0,
        },
        "aqicn": {
            "timestamp": ts,
            "aqi": 140.0,
            "pm25": 55.0,
            "pm10": 80.0,
            "temperature_c": 22.0,
            "humidity_pct": 50.0,
            "wind_speed_ms": 5.0,
        },
        "open_meteo": {
            "timestamp": ts,
            "uv_index": 4.2,
            "temperature_c": 21.0,
            "humidity_pct": 55.0,
            "wind_speed_ms": 4.0,
        },
    }

    fused = fuse_live_sources(sources)
    assert fused["temperature_c"] == 21.0
    assert fused["humidity_pct"] == 55.0
    assert fused["wind_speed_ms"] == 4.0
    assert fused["aqi"] == 140.0
    assert fused["uv_index"] == 4.2
    assert fused["rain_probability"] == 40.0


def test_fuse_live_sources_handles_api_error_and_history_fallback():
    ts = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
    sources = {
        "openweather": {"timestamp": ts, "temperature_c": 25.0, "humidity_pct": 45.0, "wind_speed_ms": 2.5},
        "aqicn": {"error": "timeout"},
        "open_meteo": {"timestamp": ts, "uv_index": 5.0},
    }
    history = pd.DataFrame([{"timestamp": datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc), "aqi": 125.0, "pm25": 48.0}])

    fused = fuse_live_sources(sources, history_df=history)
    assert fused["aqi"] == 125.0
    assert fused["pm25"] == 48.0
    assert fused["precipitation_mm"] == 0.0


def test_impute_timeseries_fills_missing_hours_and_clips_bounds():
    df = pd.DataFrame([
        {
            "timestamp": "2026-12-15T00:00:00Z",
            "aqi": 100.0,
            "temperature_c": 15.0,
            "humidity_pct": 80.0,
            "precipitation_mm": None,
            "rain_probability": None,
            "uv_index": 0.0,
            "wind_speed_ms": 2.0,
            "wind_direction_deg": 370.0,
        },
        {
            "timestamp": "2026-12-15T02:00:00Z",
            "aqi": 120.0,
            "temperature_c": 19.0,
            "humidity_pct": 110.0,
            "precipitation_mm": 1.2,
            "rain_probability": 60.0,
            "uv_index": 2.0,
            "wind_speed_ms": 4.0,
            "wind_direction_deg": 10.0,
        },
    ])

    out = impute_timeseries(df)
    assert len(out) == 3
    assert out.loc[1, "temperature_c"] == 17.0
    assert out.loc[1, "aqi"] == 110.0
    assert out.loc[0, "precipitation_mm"] == 0.0
    assert out.loc[2, "humidity_pct"] == 100.0
    assert out.loc[0, "wind_direction_deg"] == 10.0
