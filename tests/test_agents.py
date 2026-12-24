from datetime import datetime, timezone
from src.agents import graph


def test_detect_hazards_covers_all_six_metrics():
    forecasts = {
        "aqi": 215.0,
        "temperature_c": 46.0,
        "precipitation_mm": 15.0,
        "rain_probability": 80.0,
        "humidity_pct": 90.0,
        "uv_index": 9.0,
        "wind_speed_ms": 12.0,
        "wind_direction_deg": 180.0,
    }
    hazards = graph._detect_hazards(forecasts)
    metrics = {h["metric"] for h in hazards}
    assert metrics == {
        "aqi",
        "temperature_c",
        "precipitation_mm",
        "rain_probability",
        "humidity_pct",
        "uv_index",
        "wind_speed_ms",
    }


def test_detect_hazards_safe_conditions_returns_empty():
    forecasts = {
        "aqi": 65.0,
        "temperature_c": 22.0,
        "precipitation_mm": 0.0,
        "rain_probability": 10.0,
        "humidity_pct": 50.0,
        "uv_index": 3.0,
        "wind_speed_ms": 3.0,
        "wind_direction_deg": 90.0,
    }
    assert graph._detect_hazards(forecasts) == []


def test_should_generate_report_routing():
    today = datetime.now(timezone.utc).date().isoformat()
    assert graph._should_generate_report({"alerts": [{"metric": "aqi"}], "ledger_state": {"last_report_date": today}}) == "weather_report"
    assert graph._should_generate_report({"alerts": [], "ledger_state": {"last_report_date": "2020-01-01"}}) == "weather_report"
    assert graph._should_generate_report({"alerts": [], "ledger_state": {"last_report_date": today}}) == "drift"


def test_call_groq_fallback_logs_failure(monkeypatch):
    logged = []
    monkeypatch.setattr(graph, "log_agent_call", lambda *args, **kwargs: logged.append(args))

    class DummyAPI:
        groq_api_key = ""
        groq_model = "test-model"

    monkeypatch.setattr(graph, "API", DummyAPI())
    text, ok = graph._call_groq("alert_agent", "prompt", "fallback-text", "run-1")
    assert ok is False
    assert text == "fallback-text"
    assert len(logged) == 1
    assert logged[0][4] == "failed"
