from datetime import datetime, timezone
import requests
from src.config import API, CITY


def fetch_openweather(lat: float = CITY.lat, lon: float = CITY.lon, api_key: str = API.openweather_api_key) -> dict:
    if not api_key:
        raise ValueError("OPENWEATHER_API_KEY is missing")

    weather_resp = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"lat": lat, "lon": lon, "appid": api_key, "units": "metric"},
        timeout=15,
    )
    weather_resp.raise_for_status()
    w = weather_resp.json()

    forecast_resp = requests.get(
        "https://api.openweathermap.org/data/2.5/forecast",
        params={"lat": lat, "lon": lon, "appid": api_key, "units": "metric", "cnt": 1},
        timeout=15,
    )
    forecast_resp.raise_for_status()
    f_list = forecast_resp.json().get("list", [])
    pop_pct = float(f_list[0].get("pop", 0.0)) * 100.0 if f_list else 0.0

    rain_1h = float(w.get("rain", {}).get("1h", 0.0))
    return {
        "source": "openweather",
        "timestamp": datetime.fromtimestamp(w["dt"], tz=timezone.utc).replace(minute=0, second=0, microsecond=0),
        "temperature_c": float(w["main"]["temp"]),
        "humidity_pct": float(w["main"]["humidity"]),
        "precipitation_mm": rain_1h,
        "rain_probability": pop_pct,
        "wind_speed_ms": float(w["wind"].get("speed", 0.0)),
        "wind_direction_deg": float(w["wind"].get("deg", 0.0)),
    }


def fetch_aqicn(lat: float = CITY.lat, lon: float = CITY.lon, token: str = API.aqicn_api_token) -> dict:
    if not token:
        raise ValueError("AQICN_API_TOKEN is missing")

    resp = requests.get(
        f"https://api.waqi.info/feed/geo:{lat};{lon}/",
        params={"token": token},
        timeout=15,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") != "ok":
        raise RuntimeError(f"AQICN error: {payload.get('data')}")

    data = payload["data"]
    iaqi = data.get("iaqi", {})

    def _val(key: str):
        v = iaqi.get(key, {}).get("v")
        return float(v) if v is not None else None

    aqi_raw = data.get("aqi")
    aqi = float(aqi_raw) if isinstance(aqi_raw, (int, float)) else None

    return {
        "source": "aqicn",
        "timestamp": datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0),
        "aqi": aqi,
        "pm25": _val("pm25"),
        "pm10": _val("pm10"),
        "temperature_c": _val("t"),
        "humidity_pct": _val("h"),
        "wind_speed_ms": _val("w"),
    }


def fetch_open_meteo_uv(lat: float = CITY.lat, lon: float = CITY.lon) -> dict:
    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "uv_index,precipitation,temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m",
            "timezone": "UTC",
        },
        timeout=15,
    )
    resp.raise_for_status()
    cur = resp.json().get("current", {})
    return {
        "source": "open_meteo",
        "timestamp": datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0),
        "uv_index": cur.get("uv_index"),
        "temperature_c": cur.get("temperature_2m"),
        "humidity_pct": cur.get("relative_humidity_2m"),
        "precipitation_mm": cur.get("precipitation"),
        "wind_speed_ms": cur.get("wind_speed_10m"),
        "wind_direction_deg": cur.get("wind_direction_10m"),
    }


def fetch_all_sources() -> dict:
    results = {}
    for name, fn in [
        ("openweather", fetch_openweather),
        ("aqicn", fetch_aqicn),
        ("open_meteo", fetch_open_meteo_uv),
    ]:
        try:
            results[name] = fn()
        except Exception as exc:
            results[name] = {"error": str(exc)}
    return results
