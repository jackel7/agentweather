from datetime import datetime, timezone
import numpy as np
import pandas as pd
from src.config import TARGET_METRICS


def _valid_values(sources: dict, key: str, order: list[str]) -> list[float]:
    vals = []
    for name in order:
        src = sources.get(name)
        if not isinstance(src, dict) or "error" in src:
            continue
        v = src.get(key)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            vals.append(float(v))
    return vals


def _mean_or_none(vals: list[float]):
    return float(np.mean(vals)) if vals else None


def _first_or_none(vals: list[float]):
    return vals[0] if vals else None


def fuse_live_sources(sources: dict, history_df: pd.DataFrame | None = None) -> dict:
    timestamps = []
    for src in sources.values():
        if isinstance(src, dict) and "error" not in src and src.get("timestamp") is not None:
            timestamps.append(pd.Timestamp(src["timestamp"]).tz_convert("UTC") if pd.Timestamp(src["timestamp"]).tzinfo else pd.Timestamp(src["timestamp"], tz="UTC"))

    ts = max(timestamps).floor("h") if timestamps else pd.Timestamp(datetime.now(timezone.utc)).floor("h")

    record = {
        "timestamp": ts,
        "aqi": _first_or_none(_valid_values(sources, "aqi", ["aqicn"])),
        "pm25": _first_or_none(_valid_values(sources, "pm25", ["aqicn"])),
        "pm10": _first_or_none(_valid_values(sources, "pm10", ["aqicn"])),
        "temperature_c": _mean_or_none(_valid_values(sources, "temperature_c", ["openweather", "open_meteo", "aqicn"])),
        "humidity_pct": _mean_or_none(_valid_values(sources, "humidity_pct", ["openweather", "open_meteo", "aqicn"])),
        "precipitation_mm": _first_or_none(_valid_values(sources, "precipitation_mm", ["openweather", "open_meteo"])),
        "rain_probability": _first_or_none(_valid_values(sources, "rain_probability", ["openweather"])),
        "uv_index": _first_or_none(_valid_values(sources, "uv_index", ["open_meteo"])),
        "wind_speed_ms": _mean_or_none(_valid_values(sources, "wind_speed_ms", ["openweather", "open_meteo", "aqicn"])),
        "wind_direction_deg": _first_or_none(_valid_values(sources, "wind_direction_deg", ["openweather", "open_meteo"])),
    }

    if history_df is not None and not history_df.empty:
        latest = history_df.sort_values("timestamp").iloc[-1]
        for col in TARGET_METRICS + ["pm25", "pm10"]:
            if record.get(col) is None and col in latest and pd.notna(latest[col]):
                record[col] = float(latest[col])

    if record["precipitation_mm"] is None:
        record["precipitation_mm"] = 0.0
    if record["rain_probability"] is None:
        record["rain_probability"] = 0.0
    if record["uv_index"] is None:
        record["uv_index"] = 0.0

    return record


def impute_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.floor("h")
    out = out.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")

    full_idx = pd.date_range(out["timestamp"].min(), out["timestamp"].max(), freq="1h", tz="UTC")
    out = out.set_index("timestamp").reindex(full_idx).rename_axis("timestamp").reset_index()

    continuous_cols = [
        c for c in ["aqi", "pm25", "pm10", "temperature_c", "humidity_pct", "uv_index", "wind_speed_ms", "wind_direction_deg"]
        if c in out.columns
    ]
    for col in continuous_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out[col] = out[col].interpolate(method="linear", limit=6).ffill().bfill()

    for col in ["precipitation_mm", "rain_probability"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    if "humidity_pct" in out.columns:
        out["humidity_pct"] = out["humidity_pct"].clip(0.0, 100.0)
    if "rain_probability" in out.columns:
        out["rain_probability"] = out["rain_probability"].clip(0.0, 100.0)
    if "wind_direction_deg" in out.columns:
        out["wind_direction_deg"] = out["wind_direction_deg"] % 360.0
    for non_neg in ["aqi", "pm25", "pm10", "precipitation_mm", "uv_index", "wind_speed_ms"]:
        if non_neg in out.columns:
            out[non_neg] = out[non_neg].clip(lower=0.0)

    return out
