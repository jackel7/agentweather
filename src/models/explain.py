from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from src.config import BASE_DIR, TARGET_METRICS
from src.models.baseline import get_feature_columns

MODELS_DIR = BASE_DIR / "models"


def compute_shap_importance(df: pd.DataFrame, metric: str, model_path: Path | None = None, sample_size: int = 200) -> pd.DataFrame:
    path = model_path or (MODELS_DIR / f"{metric}_random_forest.joblib")
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    model = joblib.load(path)
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].fillna(0.0)
    if len(X) > sample_size:
        X = X.tail(sample_size)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    mean_abs = np.abs(shap_values).mean(axis=0)

    out = pd.DataFrame({"feature": feature_cols, "mean_abs_shap": mean_abs})
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def compute_all_shap(df: pd.DataFrame, models_dir: Path = MODELS_DIR, top_k: int = 10) -> dict[str, list[dict]]:
    results = {}
    for metric in TARGET_METRICS:
        path = models_dir / f"{metric}_random_forest.joblib"
        if not path.exists():
            continue
        imp = compute_shap_importance(df, metric, model_path=path).head(top_k)
        results[metric] = imp.to_dict(orient="records")
    return results
