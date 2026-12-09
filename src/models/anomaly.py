"""Model 4: Unsupervised Isolation Forest anomaly / candidate detector."""
from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.utils.config import load_config, resolve_path, set_global_seed
from src.utils.logging_utils import get_logger

logger = get_logger("src.models.anomaly")


def run_anomaly() -> dict[str, Any]:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])

    df = pd.read_parquet(proc_dir / "unified.parquet")
    splits = pd.read_parquet(proc_dir / "splits.parquet")
    f_inf = pd.read_parquet(proc_dir / "features_infra.parquet").drop(columns=["record_id"])
    f_tmp = pd.read_parquet(proc_dir / "features_temporal.parquet").drop(columns=["record_id"])

    X = pd.concat([f_inf, f_tmp], axis=1)
    tr = (splits["split"] == "train").to_numpy()

    iso = IsolationForest(
        n_estimators=int(cfg["models"]["anomaly"]["n_estimators"]),
        contamination=float(cfg["models"]["anomaly"]["contamination"]),
        random_state=seed,
        n_jobs=-1,
    )
    iso.fit(X.iloc[tr])
    # Convert decision_function (higher=more normal) to [0, 1] anomaly_score (higher=more anomalous)
    raw_scores = -iso.decision_function(X)
    s_min, s_max = float(raw_scores.min()), float(raw_scores.max())
    anom_score = (raw_scores - s_min) / max(1e-9, s_max - s_min)

    y_mal = (df["label_binary"] == "malicious").astype(int).to_numpy()
    order = np.argsort(-anom_score)
    prec_at = {f"precision_at_{k}": float(y_mal[order[:k]].mean()) for k in [50, 100, 200, 500]}

    joblib.dump({"model": iso, "feature_columns": list(X.columns), "s_min": s_min, "s_max": s_max}, models_dir / "anomaly.joblib")
    metrics = {
        "label_note": "anomalous — candidate for investigation (not confirmed malicious)",
        "mean_anomaly_score": float(anom_score.mean()),
        **prec_at,
    }
    with open(metrics_dir / "anomaly.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Anomaly detector P@100=%.4f, P@500=%.4f", prec_at["precision_at_100"], prec_at["precision_at_500"])
    return metrics


if __name__ == "__main__":
    run_anomaly()
