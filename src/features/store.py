import os
import pandas as pd
import hopsworks
from src.config import API

_PROJECT = None


def get_project():
    global _PROJECT
    if _PROJECT is not None:
        return _PROJECT
    api_key = (os.getenv("HOPSWORKS_API_KEY") or API.hopsworks_api_key).strip()
    project = (os.getenv("HOPSWORKS_PROJECT_NAME") or API.hopsworks_project_name).strip()
    if not api_key:
        raise ValueError("HOPSWORKS_API_KEY is missing")
    try:
        _PROJECT = hopsworks.login(api_key_value=api_key, project=project or None)
    except Exception:
        _PROJECT = hopsworks.login(api_key_value=api_key)
    return _PROJECT


def get_feature_store():
    return get_project().get_feature_store()


def _prepare_df(df: pd.DataFrame, event_time: str = "timestamp") -> pd.DataFrame:
    out = df.copy()
    if event_time in out.columns:
        out[event_time] = pd.to_datetime(out[event_time], utc=True)
        out["ts_key"] = out[event_time].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return out


def _align_schema(df: pd.DataFrame, fg) -> pd.DataFrame:
    features = getattr(fg, "features", None) or []
    if not features:
        return df
    out = df.copy()
    for feat in features:
        col = feat.name
        if col not in out.columns:
            continue
        ftype = (feat.type or "").lower()
        if ftype == "bigint":
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).round().astype("int64")
        elif ftype == "int":
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).round().astype("int32")
        elif ftype == "double":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        elif ftype == "float":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float32")
        elif ftype == "string":
            out[col] = out[col].astype(str)
    return out


def upsert_feature_group(
    df: pd.DataFrame,
    name: str,
    version: int = 1,
    primary_key: list[str] | None = None,
    event_time: str = "timestamp",
    description: str = "",
    wait: bool = True,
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
    prepared = _align_schema(prepared, fg)
    fg.insert(prepared, wait=wait)


def read_feature_group(name: str, version: int = 1) -> pd.DataFrame:
    try:
        fs = get_feature_store()
        fg = fs.get_feature_group(name=name, version=version)
        return fg.read()
    except Exception:
        return pd.DataFrame()
