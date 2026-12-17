import pandas as pd
from src.config import TARGET_METRICS


def compute_summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in TARGET_METRICS if c in df.columns]
    if df.empty or not cols:
        return pd.DataFrame()
    stats = df[cols].agg(["count", "mean", "std", "min", "median", "max"]).T
    stats["missing_pct"] = (df[cols].isna().mean() * 100.0).round(2)
    return stats.round(3)


def compute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in TARGET_METRICS if c in df.columns]
    if df.empty or not cols:
        return pd.DataFrame()
    return df[cols].corr().round(3)


def compute_hourly_profile(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "timestamp" not in df.columns:
        return pd.DataFrame()
    out = df.copy()
    out["hour"] = pd.to_datetime(out["timestamp"], utc=True).dt.hour
    cols = [c for c in TARGET_METRICS if c in out.columns]
    return out.groupby("hour")[cols].mean().round(3)
