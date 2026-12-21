from datetime import datetime, timezone
import json
import uuid
import pandas as pd
from src.features.store import read_feature_group, upsert_feature_group


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc)).floor("s")


def log_forecasts(forecasts: dict[str, float], model_versions: dict[str, str], run_id: str, target_timestamp: pd.Timestamp | None = None) -> pd.DataFrame:
    ts = _utc_now()
    target_ts = target_timestamp or (ts + pd.Timedelta(hours=24))
    rows = []
    for metric, value in forecasts.items():
        rows.append({
            "log_id": f"{run_id}_{metric}",
            "run_id": run_id,
            "timestamp": ts,
            "target_timestamp": pd.Timestamp(target_ts).tz_convert("UTC") if pd.Timestamp(target_ts).tzinfo else pd.Timestamp(target_ts, tz="UTC"),
            "metric": metric,
            "forecast": float(value),
            "model_info": str(model_versions.get(metric, "unknown")),
        })
    df = pd.DataFrame(rows)
    upsert_feature_group(
        df,
        name="forecast_ledger",
        primary_key=["log_id"],
        event_time="timestamp",
        description="Hourly 24h-ahead model forecasts",
        wait=False,
    )
    return df


def log_agent_call(
    agent_name: str,
    prompt: str,
    response: str,
    latency_ms: float,
    status: str,
    error_message: str = "",
    run_id: str = "",
) -> pd.DataFrame:
    ts = _utc_now()
    row = pd.DataFrame([{
        "call_id": str(uuid.uuid4()),
        "run_id": run_id or str(uuid.uuid4()),
        "timestamp": ts,
        "agent_name": agent_name,
        "prompt": str(prompt)[:4000],
        "response": str(response)[:4000],
        "latency_ms": float(round(latency_ms, 2)),
        "status": status,
        "error_message": str(error_message)[:1000],
    }])
    upsert_feature_group(
        row,
        name="agent_call_log",
        primary_key=["call_id"],
        event_time="timestamp",
        description="LLM call log including prompts, responses, latency, and failures",
        wait=False,
    )
    return row


def log_alerts(alerts: list[dict], run_id: str) -> pd.DataFrame:
    if not alerts:
        return pd.DataFrame()
    ts = _utc_now()
    rows = []
    for idx, alert in enumerate(alerts):
        rows.append({
            "alert_id": f"{run_id}_alert_{idx}",
            "run_id": run_id,
            "timestamp": ts,
            "metric": str(alert.get("metric", "")),
            "severity": str(alert.get("severity", "")),
            "value": float(alert.get("value", 0.0)),
            "general_public": str(alert.get("general_public", "")),
            "sensitive_groups": str(alert.get("sensitive_groups", "")),
            "outdoor_workers": str(alert.get("outdoor_workers", "")),
        })
    df = pd.DataFrame(rows)
    upsert_feature_group(
        df,
        name="weather_alerts",
        primary_key=["alert_id"],
        event_time="timestamp",
        description="Hazardous weather and AQI alerts by audience group",
        wait=False,
    )
    return df


def log_weather_report(headline: str, report_body: str, trigger_reason: str, run_id: str) -> pd.DataFrame:
    ts = _utc_now()
    row = pd.DataFrame([{
        "report_id": f"{run_id}_report",
        "run_id": run_id,
        "timestamp": ts,
        "trigger_reason": trigger_reason,
        "headline": str(headline)[:500],
        "report_body": str(report_body)[:6000],
    }])
    upsert_feature_group(
        row,
        name="weather_reports",
        primary_key=["report_id"],
        event_time="timestamp",
        description="News-style daily and alert-triggered weather reports",
        wait=False,
    )
    return row


def log_drift_events(events: list[dict], run_id: str) -> pd.DataFrame:
    if not events:
        return pd.DataFrame()
    ts = _utc_now()
    rows = []
    for idx, ev in enumerate(events):
        rows.append({
            "drift_id": f"{run_id}_drift_{idx}",
            "run_id": run_id,
            "timestamp": ts,
            "metric": str(ev["metric"]),
            "drift_type": str(ev["drift_type"]),
            "score": float(round(ev["score"], 4)),
            "threshold": float(round(ev["threshold"], 4)),
            "is_drifted": int(bool(ev["is_drifted"])),
            "action_taken": str(ev["action_taken"]),
        })
    df = pd.DataFrame(rows)
    upsert_feature_group(
        df,
        name="drift_log",
        primary_key=["drift_id"],
        event_time="timestamp",
        description="Data and model drift checks and retrain triggers",
        wait=False,
    )
    return df


def read_latest_ledger_state() -> dict:
    ledger = read_feature_group("forecast_ledger")
    reports = read_feature_group("weather_reports")
    state = {"last_forecast_time": None, "last_report_date": None, "recent_forecasts": []}

    if not ledger.empty and "timestamp" in ledger.columns:
        ledger["timestamp"] = pd.to_datetime(ledger["timestamp"], utc=True)
        latest_ts = ledger["timestamp"].max()
        state["last_forecast_time"] = latest_ts.isoformat()
        latest_rows = ledger[ledger["timestamp"] == latest_ts]
        state["recent_forecasts"] = json.loads(latest_rows[["metric", "forecast", "model_info"]].to_json(orient="records"))

    if not reports.empty and "timestamp" in reports.columns:
        reports["timestamp"] = pd.to_datetime(reports["timestamp"], utc=True)
        state["last_report_date"] = reports["timestamp"].max().date().isoformat()

    return state
