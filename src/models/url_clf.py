"""Model 1: URL classifier (LogReg, Random Forest, XGBoost + calibration + URL-only ablation)."""
from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.utils.config import load_config, resolve_path, set_global_seed
from src.utils.logging_utils import get_logger

logger = get_logger("src.models.url_clf")


def _eval_binary(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    tpr = float(tp / max(1, tp + fn))
    fpr = float(fp / max(1, fp + tn))
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall_tpr": tpr,
        "fpr": fpr,
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _threshold_for_fpr(y_val: np.ndarray, probs_val: np.ndarray, target_fpr: float = 0.01) -> float:
    neg_probs = np.sort(probs_val[y_val == 0])
    if len(neg_probs) == 0:
        return 0.5
    idx = int(np.floor((1.0 - target_fpr) * len(neg_probs)))
    idx = min(max(idx, 0), len(neg_probs) - 1)
    return float(np.clip(neg_probs[idx], 0.05, 0.99))


def run_url_clf() -> dict[str, Any]:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(proc_dir / "unified.parquet")
    splits = pd.read_parquet(proc_dir / "splits.parquet")
    f_url = pd.read_parquet(proc_dir / "features_url.parquet").drop(columns=["record_id"])
    f_inf = pd.read_parquet(proc_dir / "features_infra.parquet").drop(columns=["record_id"])

    mask_url = df["url"].notna() & (df["url"].astype(str).str.strip() != "")
    X_full = pd.concat([f_url, f_inf], axis=1).loc[mask_url].reset_index(drop=True)
    X_url_only = f_url.loc[mask_url].reset_index(drop=True)
    y = (df.loc[mask_url, "label_binary"] == "malicious").astype(int).to_numpy()
    sp = splits.loc[mask_url, "split"].to_numpy()

    tr, va, te = sp == "train", sp == "val", sp == "test"
    pos_weight = float((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum()))
    target_fpr = float(cfg["models"]["url"]["target_fpr"])

    candidates = {
        "logreg": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed))]),
        "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1),
        "xgboost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, scale_pos_weight=pos_weight, random_state=seed, eval_metric="logloss", n_jobs=-1),
    }

    comparison: dict[str, Any] = {}
    best_name, best_auc, best_model = "", -1.0, None
    for name, clf in candidates.items():
        clf.fit(X_full.iloc[tr], y[tr])
        p_val = clf.predict_proba(X_full.iloc[va])[:, 1]
        p_test = clf.predict_proba(X_full.iloc[te])[:, 1]
        thr = _threshold_for_fpr(y[va], p_val, target_fpr=target_fpr)
        res = _eval_binary(y[te], p_test, thr)
        comparison[name] = res
        if res["roc_auc"] > best_auc:
            best_auc = res["roc_auc"]
            best_name = name
            best_model = clf

    # Calibrate best model on val
    cal = CalibratedClassifierCV(best_model, method=cfg["models"]["url"]["calibration_method"], cv="prefit")
    cal.fit(X_full.iloc[va], y[va])
    p_val_cal = cal.predict_proba(X_full.iloc[va])[:, 1]
    p_test_cal = cal.predict_proba(X_full.iloc[te])[:, 1]
    thr_cal = _threshold_for_fpr(y[va], p_val_cal, target_fpr=target_fpr)
    cal_res = _eval_binary(y[te], p_test_cal, thr_cal)

    # URL-string-only ablation
    ablation_clf = XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.08, scale_pos_weight=pos_weight, random_state=seed, eval_metric="logloss", n_jobs=-1)
    ablation_clf.fit(X_url_only.iloc[tr], y[tr])
    p_val_ab = ablation_clf.predict_proba(X_url_only.iloc[va])[:, 1]
    p_test_ab = ablation_clf.predict_proba(X_url_only.iloc[te])[:, 1]
    ab_res = _eval_binary(y[te], p_test_ab, _threshold_for_fpr(y[va], p_val_ab, target_fpr=target_fpr))

    # Top-15 feature importances
    importances = {}
    if hasattr(best_model, "feature_importances_"):
        imp = pd.Series(best_model.feature_importances_, index=X_full.columns).sort_values(ascending=False).head(15)
        importances = {k: float(v) for k, v in imp.items()}

    artifact = {
        "model": cal,
        "feature_columns": list(X_full.columns),
        "threshold": thr_cal,
        "best_base_model": best_name,
    }
    joblib.dump(artifact, models_dir / "url_clf.joblib")

    metrics = {
        "best_model": best_name,
        "calibrated_test": cal_res,
        "model_comparison": comparison,
        "url_only_ablation": ab_res,
        "top_15_features": importances,
    }
    with open(metrics_dir / "url_clf.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("URL classifier (%s) test ROC-AUC=%.4f, TPR=%.4f, FPR=%.4f", best_name, cal_res["roc_auc"], cal_res["recall_tpr"], cal_res["fpr"])
    return metrics


if __name__ == "__main__":
    run_url_clf()
