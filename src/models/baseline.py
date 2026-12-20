import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from src.config import TARGET_METRICS


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"timestamp", "ts_key"}
    return [
        c for c in df.columns
        if c not in excluded and not c.startswith("target_") and pd.api.types.is_numeric_dtype(df[c])
    ]


def time_train_val_split(df: pd.DataFrame, val_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(ordered) * (1.0 - val_ratio))
    return ordered.iloc[:split_idx].reset_index(drop=True), ordered.iloc[split_idx:].reset_index(drop=True)


def evaluate_predictions(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def evaluate_naive_baseline(val_df: pd.DataFrame, metric: str) -> dict[str, float]:
    target_col = f"target_{metric}"
    if metric not in val_df.columns or target_col not in val_df.columns:
        raise ValueError(f"Missing column {metric} or {target_col}")
    return evaluate_predictions(val_df[target_col], val_df[metric])


def evaluate_all_baselines(val_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    results = {}
    for metric in TARGET_METRICS:
        if metric in val_df.columns and f"target_{metric}" in val_df.columns:
            results[metric] = evaluate_naive_baseline(val_df, metric)
    return results
