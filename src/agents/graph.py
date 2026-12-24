from datetime import datetime, timezone
import json
import time
from typing import TypedDict
import uuid
from groq import Groq
import numpy as np
import pandas as pd
import requests
from scipy.stats import ks_2samp
from statsmodels.tsa.statespace.sarimax import SARIMAX
import torch
from langgraph.graph import END, StateGraph
from src.agents.logging_store import (
    log_agent_call,
    log_alerts,
    log_drift_events,
    log_forecasts,
    log_weather_report,
    read_latest_ledger_state,
)
from src.config import API, CITY, FORECAST_HORIZON_HOURS, HAZARD_THRESHOLDS, TARGET_METRICS
from src.features.store import read_feature_group
from src.models.registry import load_registered_model
from src.models.train import WeatherLSTM, _clip_metric


class AgentState(TypedDict, total=False):
    run_id: str
    ledger_state: dict
    features_df: pd.DataFrame
    forecasts: dict[str, float]
    model_versions: dict[str, str]
    val_rmses: dict[str, float]
    alerts: list[dict]
    report: dict
    drift_events: list[dict]
    retrain_triggered: bool


def _call_groq(agent_name: str, prompt: str, fallback_text: str, run_id: str) -> tuple[str, bool]:
    start = time.perf_counter()
    if not API.groq_api_key:
        latency_ms = (time.perf_counter() - start) * 1000.0
        log_agent_call(agent_name, prompt, fallback_text, latency_ms, "failed", "GROQ_API_KEY missing", run_id)
        return fallback_text, False

    try:
        client = Groq(api_key=API.groq_api_key)
        resp = client.chat.completions.create(
            model=API.groq_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=1000,
        )
        text = (resp.choices[0].message.content or "").strip()
        latency_ms = (time.perf_counter() - start) * 1000.0
        if not text:
            raise ValueError("Empty LLM response")
        log_agent_call(agent_name, prompt, text, latency_ms, "success", "", run_id)
        return text, True
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        log_agent_call(agent_name, prompt, fallback_text, latency_ms, "failed", str(exc), run_id)
        return fallback_text, False


def _predict_single(metric: str, artifact, meta: dict, features_df: pd.DataFrame) -> float:
    model_type = meta["best_model"]
    feature_cols = meta["feature_cols"]
    ordered = features_df.sort_values("timestamp").reset_index(drop=True)

    if model_type == "sarimax":
        recent = ordered[metric].astype(float).tail(48).values if metric in ordered.columns else np.array(artifact["tail_values"])
        series = recent if len(recent) >= 24 else np.array(artifact["tail_values"], dtype=float)
        mod = SARIMAX(
            series,
            order=tuple(artifact["order"]),
            seasonal_order=tuple(artifact["seasonal_order"]),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        res = mod.filter(np.array(artifact["params"], dtype=float))
        pred = float(res.forecast(steps=FORECAST_HORIZON_HOURS)[-1])
    elif model_type == "lstm":
        seq_len = int(artifact["seq_len"])
        X = ordered[feature_cols].fillna(0.0).tail(seq_len).values
        if len(X) < seq_len:
            pad = np.repeat(X[:1], seq_len - len(X), axis=0)
            X = np.vstack([pad, X])
        X_s = artifact["scaler"].transform(X)
        net = WeatherLSTM(input_size=artifact["input_size"], hidden_size=artifact["hidden_size"])
        net.load_state_dict(artifact["state_dict"])
        net.eval()
        with torch.no_grad():
            pred = float(net(torch.tensor(X_s[None, :, :], dtype=torch.float32)).item())
    else:
        latest_x = ordered[feature_cols].fillna(0.0).tail(1)
        pred = float(artifact.predict(latest_x)[0])

    return round(float(_clip_metric(np.array([pred]), metric)[0]), 3)


def forecast_node(state: AgentState) -> AgentState:
    run_id = state.get("run_id") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    ledger_state = read_latest_ledger_state()
    features_df = read_feature_group("weather_features")
    if features_df.empty:
        raise RuntimeError("weather_features is empty in Hopsworks")

    features_df["timestamp"] = pd.to_datetime(features_df["timestamp"], utc=True)
    features_df = features_df.sort_values("timestamp").reset_index(drop=True)
    latest_ts = features_df["timestamp"].max()
    target_ts = latest_ts + pd.Timedelta(hours=FORECAST_HORIZON_HOURS)

    forecasts = {}
    model_versions = {}
    val_rmses = {}

    for metric in TARGET_METRICS:
        artifact, meta, hw_model = load_registered_model(metric)
        forecasts[metric] = _predict_single(metric, artifact, meta, features_df)
        model_versions[metric] = f"{meta['best_model']}_v{hw_model.version}"
        val_rmses[metric] = float(meta["scores"]["rmse"])

    log_forecasts(forecasts, model_versions, run_id=run_id, target_timestamp=target_ts)

    return {
        **state,
        "run_id": run_id,
        "ledger_state": ledger_state,
        "features_df": features_df,
        "forecasts": forecasts,
        "model_versions": model_versions,
        "val_rmses": val_rmses,
    }


def _detect_hazards(forecasts: dict[str, float]) -> list[dict]:
    hazards = []
    aqi = forecasts.get("aqi", 0.0)
    if aqi >= HAZARD_THRESHOLDS["aqi"]["hazardous"]:
        hazards.append({"metric": "aqi", "severity": "hazardous", "value": aqi})
    elif aqi >= HAZARD_THRESHOLDS["aqi"]["unhealthy"]:
        hazards.append({"metric": "aqi", "severity": "unhealthy", "value": aqi})
    elif aqi >= HAZARD_THRESHOLDS["aqi"]["unhealthy_sensitive"]:
        hazards.append({"metric": "aqi", "severity": "unhealthy_sensitive", "value": aqi})

    temp = forecasts.get("temperature_c", 20.0)
    if temp >= HAZARD_THRESHOLDS["temperature_c"]["extreme_heat"]:
        hazards.append({"metric": "temperature_c", "severity": "extreme_heat", "value": temp})
    elif temp >= HAZARD_THRESHOLDS["temperature_c"]["heat_advisory"]:
        hazards.append({"metric": "temperature_c", "severity": "heat_advisory", "value": temp})
    elif temp <= HAZARD_THRESHOLDS["temperature_c"]["cold_advisory"]:
        hazards.append({"metric": "temperature_c", "severity": "cold_advisory", "value": temp})

    rain = forecasts.get("precipitation_mm", 0.0)
    if rain >= HAZARD_THRESHOLDS["precipitation_mm"]["extreme_rain"]:
        hazards.append({"metric": "precipitation_mm", "severity": "extreme_rain", "value": rain})
    elif rain >= HAZARD_THRESHOLDS["precipitation_mm"]["heavy_rain"]:
        hazards.append({"metric": "precipitation_mm", "severity": "heavy_rain", "value": rain})

    rain_prob = forecasts.get("rain_probability", 0.0)
    if rain_prob >= HAZARD_THRESHOLDS["rain_probability"]["high_chance"]:
        hazards.append({"metric": "rain_probability", "severity": "high_chance", "value": rain_prob})

    hum = forecasts.get("humidity_pct", 50.0)
    if hum >= HAZARD_THRESHOLDS["humidity_pct"]["high_humidity"]:
        hazards.append({"metric": "humidity_pct", "severity": "high_humidity", "value": hum})
    elif hum <= HAZARD_THRESHOLDS["humidity_pct"]["very_dry"]:
        hazards.append({"metric": "humidity_pct", "severity": "very_dry", "value": hum})

    uv = forecasts.get("uv_index", 0.0)
    if uv >= HAZARD_THRESHOLDS["uv_index"]["extreme"]:
        hazards.append({"metric": "uv_index", "severity": "extreme", "value": uv})
    elif uv >= HAZARD_THRESHOLDS["uv_index"]["very_high"]:
        hazards.append({"metric": "uv_index", "severity": "very_high", "value": uv})
    elif uv >= HAZARD_THRESHOLDS["uv_index"]["high"]:
        hazards.append({"metric": "uv_index", "severity": "high", "value": uv})

    wind = forecasts.get("wind_speed_ms", 0.0)
    if wind >= HAZARD_THRESHOLDS["wind_speed_ms"]["gale"]:
        hazards.append({"metric": "wind_speed_ms", "severity": "gale", "value": wind})
    elif wind >= HAZARD_THRESHOLDS["wind_speed_ms"]["strong_wind"]:
        hazards.append({"metric": "wind_speed_ms", "severity": "strong_wind", "value": wind})

    return hazards


def alert_node(state: AgentState) -> AgentState:
    run_id = state["run_id"]
    forecasts = state["forecasts"]
    hazards = _detect_hazards(forecasts)
    alerts = []

    for hz in hazards:
        fallback_obj = {
            "general_public": f"{hz['severity'].replace('_', ' ').title()} alert for {hz['metric']} ({hz['value']}) in {CITY.name}. Take standard precautions.",
            "sensitive_groups": f"Sensitive groups should limit outdoor exposure due to {hz['metric']} at {hz['value']}.",
            "outdoor_workers": f"Outdoor workers should take frequent breaks and use protective gear for {hz['metric']} at {hz['value']}.",
        }
        prompt = (
            f"City: {CITY.name}. 24h forecast hazard detected: {hz['metric']} = {hz['value']} ({hz['severity']}). "
            "Return ONLY valid JSON with three short 1-sentence keys: general_public, sensitive_groups, outdoor_workers."
        )
        raw_text, ok = _call_groq("alert_agent", prompt, json.dumps(fallback_obj), run_id)
        parsed = fallback_obj
        if ok:
            try:
                start_i = raw_text.find("{")
                end_i = raw_text.rfind("}") + 1
                candidate = json.loads(raw_text[start_i:end_i])
                if all(k in candidate for k in ("general_public", "sensitive_groups", "outdoor_workers")):
                    parsed = candidate
            except Exception:
                parsed = fallback_obj

        alerts.append({**hz, **parsed})

    if alerts:
        log_alerts(alerts, run_id=run_id)

    return {**state, "alerts": alerts}


def _should_generate_report(state: AgentState) -> str:
    today_str = datetime.now(timezone.utc).date().isoformat()
    last_report_date = (state.get("ledger_state") or {}).get("last_report_date")
    if state.get("alerts") or last_report_date != today_str:
        return "weather_report"
    return "drift"


def weather_report_node(state: AgentState) -> AgentState:
    run_id = state["run_id"]
    forecasts = state["forecasts"]
    alerts = state.get("alerts", [])
    trigger_reason = "alert" if alerts else "daily"

    fallback_headline = f"{CITY.name} 24-Hour Weather & Air Quality Outlook"
    fallback_body = (
        f"Over the next 24 hours in {CITY.name}, temperatures are forecast around {forecasts.get('temperature_c')}°C "
        f"with humidity near {forecasts.get('humidity_pct')}% and AQI projected at {forecasts.get('aqi')}. "
        f"Precipitation is expected around {forecasts.get('precipitation_mm')} mm (rain probability {forecasts.get('rain_probability')}%), "
        f"UV index near {forecasts.get('uv_index')}, and winds around {forecasts.get('wind_speed_ms')} m/s "
        f"from {forecasts.get('wind_direction_deg')}°. Active alerts: {len(alerts)}."
    )

    prompt = (
        f"Write a concise news-style 24-hour weather report (1 headline line followed by 1 short paragraph) for {CITY.name}. "
        f"Forecasts: {json.dumps(forecasts)}. Active alerts: {json.dumps(alerts)}."
    )
    text, ok = _call_groq("weather_report_agent", prompt, f"{fallback_headline}\n{fallback_body}", run_id)

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    headline = lines[0].lstrip("#* ").rstrip("*") if lines else fallback_headline
    body = "\n".join(lines[1:]).strip() if len(lines) > 1 else fallback_body

    log_weather_report(headline, body, trigger_reason=trigger_reason, run_id=run_id)
    return {**state, "report": {"headline": headline, "body": body, "trigger_reason": trigger_reason, "llm_used": ok}}


def _trigger_github_retrain() -> str:
    if not API.github_token or not API.github_repo:
        return "retrain_recommended_no_github_token"
    try:
        resp = requests.post(
            f"https://api.github.com/repos/{API.github_repo}/actions/workflows/train.yml/dispatches",
            headers={
                "Authorization": f"Bearer {API.github_token}",
                "Accept": "application/vnd.github+json",
            },
            json={"ref": "main"},
            timeout=15,
        )
        if resp.status_code in (200, 201, 204):
            return "retrain_triggered"
        return f"retrain_dispatch_failed_{resp.status_code}"
    except Exception as exc:
        return f"retrain_dispatch_error_{type(exc).__name__}"


def drift_node(state: AgentState) -> AgentState:
    run_id = state["run_id"]
    features_df = state["features_df"]
    val_rmses = state.get("val_rmses", {})

    train_df = read_feature_group("weather_training")
    ledger_df = read_feature_group("forecast_ledger")

    events = []
    any_drifted = False
    ks_threshold = 0.35
    model_drift_ratio = 1.5

    live_recent = features_df.sort_values("timestamp").tail(48)
    for metric in TARGET_METRICS:
        if metric in train_df.columns and metric in live_recent.columns:
            ref_vals = pd.to_numeric(train_df[metric], errors="coerce").dropna().values
            cur_vals = pd.to_numeric(live_recent[metric], errors="coerce").dropna().values
            if len(ref_vals) >= 24 and len(cur_vals) >= 12:
                stat, p_val = ks_2samp(ref_vals, cur_vals)
                is_drifted = bool(stat > ks_threshold and p_val < 0.01)
                if is_drifted:
                    any_drifted = True
                events.append({
                    "metric": metric,
                    "drift_type": "data_drift",
                    "score": float(stat),
                    "threshold": ks_threshold,
                    "is_drifted": is_drifted,
                    "action_taken": "drift_detected" if is_drifted else "none",
                })

    if not ledger_df.empty and "target_timestamp" in ledger_df.columns:
        ledger_df["target_timestamp"] = pd.to_datetime(ledger_df["target_timestamp"], utc=True).dt.floor("h")
        obs = features_df.copy()
        obs["timestamp"] = pd.to_datetime(obs["timestamp"], utc=True).dt.floor("h")
        for metric in TARGET_METRICS:
            sub = ledger_df[ledger_df["metric"] == metric]
            if sub.empty or metric not in obs.columns:
                continue
            joined = pd.merge(sub, obs[["timestamp", metric]], left_on="target_timestamp", right_on="timestamp", how="inner")
            if len(joined) >= 6:
                recent_rmse = float(np.sqrt(np.mean((joined["forecast"].astype(float) - joined[metric].astype(float)) ** 2)))
                base_rmse = float(val_rmses.get(metric, 0.0))
                threshold = max(base_rmse * model_drift_ratio, 1e-3)
                is_drifted = bool(base_rmse > 0 and recent_rmse > threshold)
                if is_drifted:
                    any_drifted = True
                events.append({
                    "metric": metric,
                    "drift_type": "model_drift",
                    "score": recent_rmse,
                    "threshold": threshold,
                    "is_drifted": is_drifted,
                    "action_taken": "drift_detected" if is_drifted else "none",
                })

    retrain_triggered = False
    if any_drifted:
        action = _trigger_github_retrain()
        retrain_triggered = action == "retrain_triggered"
        for ev in events:
            if ev["is_drifted"]:
                ev["action_taken"] = action

    if events:
        log_drift_events(events, run_id=run_id)

    return {**state, "drift_events": events, "retrain_triggered": retrain_triggered}


def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("forecast", forecast_node)
    graph.add_node("alert", alert_node)
    graph.add_node("weather_report", weather_report_node)
    graph.add_node("drift", drift_node)

    graph.set_entry_point("forecast")
    graph.add_edge("forecast", "alert")
    graph.add_conditional_edges(
        "alert",
        _should_generate_report,
        {"weather_report": "weather_report", "drift": "drift"},
    )
    graph.add_edge("weather_report", "drift")
    graph.add_edge("drift", END)
    return graph.compile()


def run_agent_pipeline() -> AgentState:
    app = build_agent_graph()
    return app.invoke({})


if __name__ == "__main__":
    result = run_agent_pipeline()
    print("Run ID:", result.get("run_id"))
    print("Forecasts:", result.get("forecasts"))
    print("Alerts:", len(result.get("alerts", [])))
    print("Report:", (result.get("report") or {}).get("headline"))
    print("Drift events:", len(result.get("drift_events", [])))
    print("Retrain triggered:", result.get("retrain_triggered"))
