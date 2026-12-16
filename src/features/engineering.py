import numpy as np
import pandas as pd
from src.config import FORECAST_HORIZON_HOURS, TARGET_METRICS


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], utc=True)
    out["hour"] = ts.dt.hour
    out["day"] = ts.dt.day
    out["month"] = ts.dt.month
    out["day_of_week"] = ts.dt.dayofweek
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    return out


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    for col in TARGET_METRICS:
        if col not in out.columns:
            continue
        out[f"{col}_diff_1h"] = out[col].diff(1).fillna(0.0)
        out[f"{col}_diff_3h"] = out[col].diff(3).fillna(0.0)
        out[f"{col}_roll_mean_3h"] = out[col].rolling(window=3, min_periods=1).mean()
        out[f"{col}_roll_mean_6h"] = out[col].rolling(window=6, min_periods=1).mean()
        out[f"{col}_roll_mean_24h"] = out[col].rolling(window=24, min_periods=1).mean()
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_time_features(df)
    out = add_derived_features(out)
    return out


def create_shifted_targets(df: pd.DataFrame, horizon_hours: int = FORECAST_HORIZON_HOURS) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    target_cols = []
    for col in TARGET_METRICS:
        if col in out.columns:
            target_col = f"target_{col}"
            out[target_col] = out[col].shift(-horizon_hours)
            target_cols.append(target_col)

    train_df = out.dropna(subset=target_cols).reset_index(drop=True)
    latest_inference_df = out[out[target_cols].isna().any(axis=1)].reset_index(drop=True)
    return train_df, latest_inference_df
