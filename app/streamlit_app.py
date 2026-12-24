import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

try:
    for key in ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT_NAME", "CITY_NAME", "CITY_LAT", "CITY_LON", "CITY_TIMEZONE"):
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key]).strip()
except Exception:
    pass

import pandas as pd
import plotly.express as px
from src.config import CITY, TARGET_METRICS
from src.eda.analyze import compute_correlations, compute_hourly_profile, compute_summary_stats
from src.features.store import read_feature_group

st.set_page_config(page_title=f"AgentWeather — {CITY.name}", layout="wide")


@st.cache_data(ttl=300)
def load_table(name: str) -> pd.DataFrame:
    df = read_feature_group(name)
    if not df.empty and "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def compass_direction(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int(((float(deg) % 360) + 22.5) // 45) % 8
    return dirs[idx]


def aqi_label(val: float) -> str:
    if val >= 300:
        return "Hazardous"
    if val >= 200:
        return "Very Unhealthy"
    if val >= 150:
        return "Unhealthy"
    if val >= 100:
        return "Moderate"
    return "Good"


st.title(f"AgentWeather — {CITY.name}")
st.caption(f"24-Hour Weather & Air Quality Forecast ({CITY.lat}°N, {CITY.lon}°E | {CITY.timezone})")

if st.sidebar.button("Refresh Data"):
    st.cache_data.clear()
    st.rerun()

features_df = load_table("weather_features")
ledger_df = load_table("forecast_ledger")
alerts_df = load_table("weather_alerts")
reports_df = load_table("weather_reports")
calls_df = load_table("agent_call_log")
drift_df = load_table("drift_log")
shap_df = load_table("shap_importance")

tab_report, tab_activity, tab_eda, tab_drift = st.tabs([
    "Weather Report & 24h Forecast",
    "Agent Activity & Alerts",
    "EDA & SHAP Explainability",
    "Drift & LLM Monitoring",
])

with tab_report:
    if not ledger_df.empty:
        latest_run_ts = ledger_df["timestamp"].max()
        latest_fc = ledger_df[ledger_df["timestamp"] == latest_run_ts].set_index("metric")
        fc_map = {m: float(latest_fc.loc[m, "forecast"]) for m in TARGET_METRICS if m in latest_fc.index}
        st.caption(f"Latest forecast generated: {latest_run_ts.strftime('%Y-%m-%d %H:%M UTC')}")

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        aqi_val = fc_map.get("aqi", 0.0)
        c1.metric("AQI (24h)", f"{aqi_val:.0f}", aqi_label(aqi_val))
        c2.metric("Temperature", f"{fc_map.get('temperature_c', 0.0):.1f} °C")
        c3.metric("Rain", f"{fc_map.get('precipitation_mm', 0.0):.2f} mm", f"{fc_map.get('rain_probability', 0.0):.0f}% chance")
        c4.metric("Humidity", f"{fc_map.get('humidity_pct', 0.0):.0f}%")
        c5.metric("UV Index", f"{fc_map.get('uv_index', 0.0):.1f}")
        w_dir = fc_map.get("wind_direction_deg", 0.0)
        c6.metric("Wind", f"{fc_map.get('wind_speed_ms', 0.0):.1f} m/s", f"{w_dir:.0f}° ({compass_direction(w_dir)})")

        st.subheader("News-Style Weather Report")
        if not reports_df.empty:
            latest_rep = reports_df.iloc[-1]
            st.markdown(f"### {latest_rep['headline']}")
            st.write(latest_rep["report_body"])
            st.caption(f"Published: {latest_rep['timestamp'].strftime('%Y-%m-%d %H:%M UTC')} | Trigger: {latest_rep['trigger_reason']}")
        else:
            st.info("No weather report generated yet.")

        st.subheader("Forecast Ledger History")
        selected_fc_metric = st.selectbox("Select metric", TARGET_METRICS, key="fc_hist_metric")
        sub_fc = ledger_df[ledger_df["metric"] == selected_fc_metric]
        if not sub_fc.empty:
            fig = px.line(sub_fc, x="timestamp", y="forecast", markers=True, title=f"Logged 24h Forecasts — {selected_fc_metric}")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(latest_fc[["forecast", "model_info"]].reset_index(), use_container_width=True)
    else:
        st.info("Forecast ledger is empty. Run the hourly agent workflow to populate forecasts.")

with tab_activity:
    st.subheader("Active Hazard Alerts")
    if not alerts_df.empty:
        latest_alert_ts = alerts_df["timestamp"].max()
        recent_alerts = alerts_df[alerts_df["timestamp"] == latest_alert_ts]
        st.caption(f"Latest alert check: {latest_alert_ts.strftime('%Y-%m-%d %H:%M UTC')}")
        for _, row in recent_alerts.iterrows():
            with st.container(border=True):
                st.markdown(f"**{row['metric'].upper()} — {row['severity'].replace('_', ' ').title()}** (Forecast: `{row['value']}`)")
                a1, a2, a3 = st.columns(3)
                a1.markdown(f"**General Public**\n\n{row['general_public']}")
                a2.markdown(f"**Sensitive Groups**\n\n{row['sensitive_groups']}")
                a3.markdown(f"**Outdoor Workers**\n\n{row['outdoor_workers']}")

        with st.expander("All Logged Alerts"):
            st.dataframe(alerts_df.sort_values("timestamp", ascending=False), use_container_width=True)
    else:
        st.success("No hazardous weather or AQI alerts triggered.")

    st.subheader("Recent Agent LLM Activity")
    if not calls_df.empty:
        cols = [c for c in ["timestamp", "agent_name", "status", "latency_ms", "error_message"] if c in calls_df.columns]
        st.dataframe(calls_df.sort_values("timestamp", ascending=False)[cols].head(25), use_container_width=True)
    else:
        st.info("No agent LLM calls logged yet.")

with tab_eda:
    st.subheader("Exploratory Data Analysis")
    if not features_df.empty:
        st.dataframe(compute_summary_stats(features_df), use_container_width=True)

        e1, e2 = st.columns(2)
        with e1:
            corr = compute_correlations(features_df)
            if not corr.empty:
                fig_corr = px.imshow(corr, text_auto=True, aspect="auto", title="Metric Correlation Matrix")
                st.plotly_chart(fig_corr, use_container_width=True)
        with e2:
            hourly = compute_hourly_profile(features_df)
            eda_metric = st.selectbox("Metric for hourly cycle & trend", TARGET_METRICS, key="eda_metric")
            if not hourly.empty and eda_metric in hourly.columns:
                fig_hr = px.line(hourly.reset_index(), x="hour", y=eda_metric, markers=True, title=f"Average Hourly Cycle (UTC) — {eda_metric}")
                st.plotly_chart(fig_hr, use_container_width=True)

        if eda_metric in features_df.columns:
            fig_ts = px.line(features_df.tail(240), x="timestamp", y=eda_metric, title=f"Recent 10-Day Trend — {eda_metric}")
            st.plotly_chart(fig_ts, use_container_width=True)
    else:
        st.info("No feature observations available yet.")

    st.subheader("SHAP Feature Importance")
    if not shap_df.empty:
        latest_shap_ts = shap_df["timestamp"].max()
        latest_shap = shap_df[shap_df["timestamp"] == latest_shap_ts]
        shap_metric = st.selectbox("Select metric for SHAP explanation", TARGET_METRICS, key="shap_metric")
        sub_shap = (
            latest_shap[latest_shap["metric"] == shap_metric]
            .drop_duplicates(subset=["feature"])
            .sort_values("mean_abs_shap", ascending=True)
        )
        if not sub_shap.empty:
            fig_shap = px.bar(
                sub_shap,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                title=f"Top SHAP Features — {shap_metric}",
            )
            st.plotly_chart(fig_shap, use_container_width=True)
        else:
            st.info(f"No SHAP values found for {shap_metric}.")
    else:
        st.info("SHAP importance table is empty. Run the training workflow to compute SHAP explanations.")

with tab_drift:
    st.subheader("Data & Model Drift Events")
    if not drift_df.empty:
        latest_drift_ts = drift_df["timestamp"].max()
        latest_drift = drift_df[drift_df["timestamp"] == latest_drift_ts]
        drifted_count = int(latest_drift["is_drifted"].sum()) if "is_drifted" in latest_drift.columns else 0

        d1, d2, d3 = st.columns(3)
        d1.metric("Latest Drift Checks", len(latest_drift))
        d2.metric("Drifted Metrics", drifted_count)
        d3.metric("Total Logged Events", len(drift_df))

        fig_drift = px.bar(
            latest_drift,
            x="metric",
            y="score",
            color="drift_type",
            barmode="group",
            title=f"Latest Drift Scores ({latest_drift_ts.strftime('%Y-%m-%d %H:%M UTC')})",
        )
        st.plotly_chart(fig_drift, use_container_width=True)
        st.dataframe(
            drift_df.sort_values("timestamp", ascending=False)[
                ["timestamp", "metric", "drift_type", "score", "threshold", "is_drifted", "action_taken"]
            ].head(40),
            use_container_width=True,
        )
    else:
        st.info("No drift events logged yet.")

    st.subheader("Failed Agent Calls")
    if not calls_df.empty:
        total_calls = len(calls_df)
        failed_calls = calls_df[calls_df["status"] != "success"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Total LLM Calls", total_calls)
        m2.metric("Failed Calls", len(failed_calls))
        avg_lat = float(calls_df["latency_ms"].mean()) if "latency_ms" in calls_df.columns else 0.0
        m3.metric("Avg Latency", f"{avg_lat:.0f} ms")

        if not failed_calls.empty:
            st.dataframe(
                failed_calls.sort_values("timestamp", ascending=False)[
                    ["timestamp", "agent_name", "status", "latency_ms", "error_message", "prompt"]
                ],
                use_container_width=True,
            )
        else:
            st.success("Zero failed LLM calls logged so far.")
    else:
        st.info("No LLM call logs available yet.")
