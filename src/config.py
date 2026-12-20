import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class CityConfig:
    name: str = os.getenv("CITY_NAME", "Rahim Yar Khan")
    lat: float = float(os.getenv("CITY_LAT", "28.4212"))
    lon: float = float(os.getenv("CITY_LON", "70.2989"))
    timezone: str = os.getenv("CITY_TIMEZONE", "Asia/Karachi")


@dataclass(frozen=True)
class APIConfig:
    openweather_api_key: str = os.getenv("OPENWEATHER_API_KEY", "")
    aqicn_api_token: str = os.getenv("AQICN_API_TOKEN", "")
    hopsworks_api_key: str = os.getenv("HOPSWORKS_API_KEY", "")
    hopsworks_project_name: str = os.getenv("HOPSWORKS_PROJECT_NAME", "agentweather_AliNaeem")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    github_token: str = os.getenv("GITHUB_TOKEN", "")
    github_repo: str = os.getenv("GITHUB_REPO", "")


TARGET_METRICS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "rain_probability",
    "humidity_pct",
    "uv_index",
    "wind_speed_ms",
    "wind_direction_deg",
]

FORECAST_HORIZON_HOURS = 24

HAZARD_THRESHOLDS = {
    "aqi": {"moderate": 100, "unhealthy_sensitive": 150, "unhealthy": 200, "hazardous": 300},
    "temperature_c": {"heat_advisory": 40.0, "extreme_heat": 45.0, "cold_advisory": 5.0},
    "precipitation_mm": {"heavy_rain": 10.0, "extreme_rain": 25.0},
    "rain_probability": {"high_chance": 70.0},
    "humidity_pct": {"high_humidity": 85.0, "very_dry": 15.0},
    "uv_index": {"high": 6.0, "very_high": 8.0, "extreme": 11.0},
    "wind_speed_ms": {"strong_wind": 10.8, "gale": 17.2},
}

CITY = CityConfig()
API = APIConfig()
