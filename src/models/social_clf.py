"""Model 3: Social account classifier (genuine vs bot/fake)."""
from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from xgboost import XGBClassifier

from src.utils.config import load_config, resolve_path, set_global_seed
from src.utils.logging_utils import get_logger

logger = get_logger("src.models.social_clf")


def run_social_clf() -> dict[str, Any]:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])

    soc_raw = pd.read_parquet(proc_dir / "social_accounts.parquet")
    soc_feats = pd.read_parquet(proc_dir / "features_social.parquet")
    splits = pd.read_parquet(proc_dir / "splits.parquet")

    merged = soc_feats.merge(soc_raw[["record_id", "fake"]], on="record_id").merge(splits[["record_id", "split"]], on="record_id")
    X = merged.drop(columns=["record_id", "fake", "split"])
    y = merged["fake"].astype(int).to_numpy()
    sp = merged["split"].to_numpy()
    tr, te = sp == "train", sp == "test"

    rf = RandomForestClassifier(n_estimators=int(cfg["models"]["social"]["n_estimators"]), random_state=seed, n_jobs=-1)
    rf.fit(X.iloc[tr], y[tr])
    p_rf = rf.predict(X.iloc[te])

    xgb = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.08, random_state=seed, eval_metric="logloss", n_jobs=-1)
    xgb.fit(X.iloc[tr], y[tr])
    p_xgb = xgb.predict(X.iloc[te])

    best_model, best_pred, best_name = (xgb, p_xgb, "xgboost") if f1_score(y[te], p_xgb) >= f1_score(y[te], p_rf) else (rf, p_rf, "random_forest")
    joblib.dump({"model": best_model, "feature_columns": list(X.columns)}, models_dir / "social_clf.joblib")

    metrics = {
        "best_model": best_name,
        "accuracy": float(accuracy_score(y[te], best_pred)),
        "precision": float(precision_score(y[te], best_pred, zero_division=0)),
        "recall": float(recall_score(y[te], best_pred, zero_division=0)),
        "f1": float(f1_score(y[te], best_pred, zero_division=0)),
        "classification_report": classification_report(y[te], best_pred, output_dict=True, zero_division=0),
    }
    with open(metrics_dir / "social_clf.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Social classifier (%s) acc=%.4f f1=%.4f", best_name, metrics["accuracy"], metrics["f1"])
    return metrics


if __name__ == "__main__":
    run_social_clf()
