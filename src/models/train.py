import json
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from src.config import BASE_DIR, FORECAST_HORIZON_HOURS, TARGET_METRICS
from src.features.store import read_feature_group
from src.models.baseline import (
    evaluate_naive_baseline,
    evaluate_predictions,
    get_feature_columns,
    time_train_val_split,
)

warnings.filterwarnings("ignore")

MODELS_DIR = BASE_DIR / "models"


class WeatherLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int = 24):
    xs, ys = [], []
    for i in range(seq_len - 1, len(X)):
        xs.append(X[i - seq_len + 1 : i + 1])
        ys.append(y[i])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def _clip_metric(preds: np.ndarray, metric: str) -> np.ndarray:
    arr = np.asarray(preds, dtype=float)
    if metric in {"humidity_pct", "rain_probability"}:
        return np.clip(arr, 0.0, 100.0)
    if metric == "wind_direction_deg":
        return np.mod(arr, 360.0)
    if metric in {"aqi", "precipitation_mm", "uv_index", "wind_speed_ms"}:
        return np.clip(arr, 0.0, None)
    return arr


def train_ridge(X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray, metric: str):
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(X_train, y_train)
    preds = _clip_metric(model.predict(X_val), metric)
    return model, evaluate_predictions(y_val, preds)


def train_random_forest(X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray, metric: str):
    model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    preds = _clip_metric(model.predict(X_val), metric)
    return model, evaluate_predictions(y_val, preds)


def train_sarimax(train_df: pd.DataFrame, val_df: pd.DataFrame, metric: str, horizon: int = FORECAST_HORIZON_HOURS):
    target_col = f"target_{metric}"
    train_series = train_df[metric].astype(float).values
    val_obs = val_df[metric].astype(float).values
    val_targets = val_df[target_col].astype(float).values
    window = train_series[-400:] if len(train_series) > 400 else train_series

    model = SARIMAX(
        window,
        order=(1, 0, 1),
        seasonal_order=(1, 0, 0, 24),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False, maxiter=50)

    cur = fitted
    preds = []
    for start in range(0, len(val_df), horizon):
        end = min(start + horizon, len(val_df))
        chunk_len = end - start
        obs_now = val_obs[start:end]
        cur = cur.append(obs_now, refit=False)
        fc = cur.forecast(steps=horizon)
        preds.extend(fc[:chunk_len].tolist())

    preds_arr = _clip_metric(np.asarray(preds, dtype=float), metric)
    artifact = {
        "type": "sarimax",
        "order": [1, 0, 1],
        "seasonal_order": [1, 0, 0, 24],
        "params": fitted.params.tolist(),
        "tail_values": np.concatenate([window, val_obs])[-48:].tolist(),
    }
    return artifact, evaluate_predictions(val_targets, preds_arr)


def train_lstm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    feature_cols: list[str],
    metric: str,
    seq_len: int = 24,
    epochs: int = 15,
    batch_size: int = 64,
):
    torch.manual_seed(42)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train.values)
    X_va_s = scaler.transform(X_val.values)

    X_seq_tr, y_seq_tr = _make_sequences(X_tr_s, y_train, seq_len=seq_len)
    X_combined = np.vstack([X_tr_s[-(seq_len - 1) :], X_va_s])
    y_combined = np.concatenate([np.zeros(seq_len - 1), y_val])
    X_seq_va, y_seq_va = _make_sequences(X_combined, y_combined, seq_len=seq_len)

    model = WeatherLSTM(input_size=X_tr_s.shape[1], hidden_size=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    x_t = torch.tensor(X_seq_tr, dtype=torch.float32)
    y_t = torch.tensor(y_seq_tr, dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x_t))
        for start in range(0, len(x_t), batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(x_t[idx]), y_t[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_seq_va, dtype=torch.float32)).numpy()

    preds = _clip_metric(preds, metric)
    artifact = {
        "type": "lstm",
        "state_dict": model.state_dict(),
        "input_size": int(X_tr_s.shape[1]),
        "hidden_size": 32,
        "seq_len": seq_len,
        "scaler": scaler,
        "feature_cols": feature_cols,
    }
    return artifact, evaluate_predictions(y_seq_va, preds)


def _save_artifact(metric: str, model_name: str, artifact, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if model_name == "lstm":
        path = out_dir / f"{metric}_lstm.pt"
        torch.save(artifact, path)
    else:
        path = out_dir / f"{metric}_{model_name}.joblib"
        joblib.dump(artifact, path)
    return path


def train_all_metrics(df: pd.DataFrame, out_dir: Path = MODELS_DIR) -> dict:
    if df.empty:
        raise ValueError("Training dataframe is empty")

    out_dir.mkdir(parents=True, exist_ok=True)
    feature_cols = get_feature_columns(df)
    train_df, val_df = time_train_val_split(df, val_ratio=0.2)

    X_train = train_df[feature_cols].fillna(0.0)
    X_val = val_df[feature_cols].fillna(0.0)

    results = {}
    for metric in TARGET_METRICS:
        target_col = f"target_{metric}"
        if target_col not in df.columns:
            continue

        y_train = train_df[target_col].astype(float).values
        y_val = val_df[target_col].astype(float).values

        baseline_scores = evaluate_naive_baseline(val_df, metric)
        sarimax_art, sarimax_scores = train_sarimax(train_df, val_df, metric)
        ridge_art, ridge_scores = train_ridge(X_train, y_train, X_val, y_val, metric)
        rf_art, rf_scores = train_random_forest(X_train, y_train, X_val, y_val, metric)
        lstm_art, lstm_scores = train_lstm(X_train, y_train, X_val, y_val, feature_cols, metric)

        candidates = {
            "sarimax": (sarimax_art, sarimax_scores),
            "ridge": (ridge_art, ridge_scores),
            "random_forest": (rf_art, rf_scores),
            "lstm": (lstm_art, lstm_scores),
        }

        best_name = min(candidates, key=lambda name: candidates[name][1]["rmse"])
        best_art, best_scores = candidates[best_name]
        artifact_path = _save_artifact(metric, best_name, best_art, out_dir)
        rf_path = _save_artifact(metric, "random_forest", rf_art, out_dir)

        results[metric] = {
            "baseline_24h": baseline_scores,
            "models": {name: scores for name, (_, scores) in candidates.items()},
            "best_model": best_name,
            "best_scores": best_scores,
            "beats_baseline": best_scores["rmse"] < baseline_scores["rmse"],
            "artifact_path": str(artifact_path),
            "rf_explain_path": str(rf_path),
            "feature_cols": feature_cols,
        }
        print(
            f"{metric}: best={best_name} rmse={best_scores['rmse']} "
            f"(baseline={baseline_scores['rmse']})"
        )

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    data = read_feature_group("weather_training")
    train_all_metrics(data)
