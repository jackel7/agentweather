import json
from pathlib import Path
import joblib
import torch
from src.features.store import get_project


def _model_name(metric: str) -> str:
    return f"agentweather_{metric}"


def _get_current_best_rmse(mr, metric: str):
    try:
        models = mr.get_models(name=_model_name(metric))
        if not models:
            return None
        latest = max(models, key=lambda m: m.version)
        val = latest.training_metrics.get("rmse")
        return float(val) if val is not None else None
    except Exception:
        return None


def register_best_models(metrics_results: dict, force: bool = False) -> dict:
    mr = get_project().get_model_registry()
    summary = {}

    for metric, info in metrics_results.items():
        new_rmse = float(info["best_scores"]["rmse"])
        prev_rmse = _get_current_best_rmse(mr, metric)
        artifact_path = Path(info["artifact_path"])

        if not force and prev_rmse is not None and new_rmse >= prev_rmse:
            summary[metric] = {
                "registered": False,
                "reason": f"new rmse {new_rmse} did not beat current {prev_rmse}",
                "best_model": info["best_model"],
                "rmse": new_rmse,
            }
            continue

        model_dir = artifact_path.parent / f"reg_{metric}"
        model_dir.mkdir(parents=True, exist_ok=True)
        dest_artifact = model_dir / artifact_path.name
        dest_artifact.write_bytes(artifact_path.read_bytes())

        meta = {
            "metric": metric,
            "best_model": info["best_model"],
            "artifact_filename": artifact_path.name,
            "scores": info["best_scores"],
            "baseline_24h": info["baseline_24h"],
            "feature_cols": info["feature_cols"],
        }
        (model_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

        hw_metrics = {
            "rmse": float(info["best_scores"]["rmse"]),
            "mae": float(info["best_scores"]["mae"]),
            "r2": float(info["best_scores"]["r2"]),
            "baseline_rmse": float(info["baseline_24h"]["rmse"]),
        }
        hw_model = mr.python.create_model(
            name=_model_name(metric),
            metrics=hw_metrics,
            description=f"{info['best_model']} model for {metric} 24h forecast",
        )
        hw_model.save(str(model_dir))
        summary[metric] = {
            "registered": True,
            "version": hw_model.version,
            "best_model": info["best_model"],
            "rmse": new_rmse,
            "previous_rmse": prev_rmse,
        }

    return summary


def load_registered_model(metric: str, download_dir: Path | None = None):
    mr = get_project().get_model_registry()
    models = mr.get_models(name=_model_name(metric))
    if not models:
        raise FileNotFoundError(f"No registered model for {metric}")
    latest = max(models, key=lambda m: m.version)
    model_dir = Path(latest.download(local_path=str(download_dir) if download_dir else None))
    meta = json.loads((model_dir / "metadata.json").read_text())
    artifact_path = model_dir / meta["artifact_filename"]

    if meta["best_model"] == "lstm":
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
    else:
        artifact = joblib.load(artifact_path)

    return artifact, meta, latest
