from datetime import datetime, timezone
import pandas as pd
from src.features.engineering import create_shifted_targets
from src.features.store import read_feature_group, upsert_feature_group
from src.models.explain import compute_all_shap
from src.models.registry import register_best_models
from src.models.train import train_all_metrics


def run_training_pipeline() -> dict:
    features_df = read_feature_group("weather_features")
    if features_df.empty:
        train_df = read_feature_group("weather_training")
    else:
        features_df["timestamp"] = pd.to_datetime(features_df["timestamp"], utc=True)
        train_df, _ = create_shifted_targets(features_df)
        upsert_feature_group(
            train_df,
            name="weather_training",
            description="Training dataset with 24h shifted targets",
            wait=False,
        )

    results = train_all_metrics(train_df)
    registry_summary = register_best_models(results)

    shap_dict = compute_all_shap(train_df, top_k=10)
    ts = pd.Timestamp(datetime.now(timezone.utc)).floor("s")
    shap_rows = []
    for metric, items in shap_dict.items():
        for rank, item in enumerate(items):
            shap_rows.append({
                "shap_id": f"{metric}_{rank}",
                "timestamp": ts,
                "metric": metric,
                "feature": str(item["feature"]),
                "mean_abs_shap": float(round(item["mean_abs_shap"], 6)),
            })
    if shap_rows:
        upsert_feature_group(
            pd.DataFrame(shap_rows),
            name="shap_importance",
            primary_key=["shap_id"],
            event_time="timestamp",
            description="Top SHAP feature importances per target metric",
            wait=False,
        )

    return {"training": results, "registry": registry_summary, "shap_metrics": list(shap_dict.keys())}


if __name__ == "__main__":
    out = run_training_pipeline()
    print("Registry summary:", out["registry"])
    print("SHAP logged for:", out["shap_metrics"])
