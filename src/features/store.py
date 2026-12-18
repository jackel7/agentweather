import pandas as pd
import hopsworks
from src.config import API


def get_project():
    if not API.hopsworks_api_key:
        raise ValueError("HOPSWORKS_API_KEY is missing")
    return hopsworks.login(
        api_key_value=API.hopsworks_api_key,
        project=API.hopsworks_project_name,
    )


def get_feature_store():
    return get_project().get_feature_store()


def _prepare_df(df: pd.DataFrame, event_time: str = "timestamp") -> pd.DataFrame:
    out = df.copy()
    if event_time in out.columns:
        out[event_time] = pd.to_datetime(out[event_time], utc=True)
        out["ts_key"] = out[event_time].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return out


def upsert_feature_group(
    df: pd.DataFrame,
    name: str,
    version: int = 1,
    primary_key: list[str] | None = None,
    event_time: str = "timestamp",
    description: str = "",
) -> None:
    if df.empty:
        return
    fs = get_feature_store()
    prepared = _prepare_df(df, event_time=event_time)
    pk = primary_key or ["ts_key"]
    fg = fs.get_or_create_feature_group(
        name=name,
        version=version,
        primary_key=pk,
        event_time=event_time if event_time in prepared.columns else None,
        description=description or name,
        online_enabled=False,
        time_travel_format="HUDI",
    )
    fg.insert(prepared, wait=True)


def read_feature_group(name: str, version: int = 1) -> pd.DataFrame:
    fs = get_feature_store()
    try:
        fg = fs.get_feature_group(name=name, version=version)
        return fg.read()
    except Exception:
        return pd.DataFrame()
