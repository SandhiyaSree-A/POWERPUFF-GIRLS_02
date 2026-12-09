"""Task 9: Threat identification fusion across Models 1-4."""
from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.utils.config import load_config, resolve_path, set_global_seed
from src.utils.logging_utils import get_logger

logger = get_logger("src.models.fusion")


def run_fusion() -> dict[str, Any]:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    emb_dir = resolve_path(cfg["paths"]["embeddings_cache"])

    df = pd.read_parquet(proc_dir / "unified.parquet")
    splits = pd.read_parquet(proc_dir / "splits.parquet")
    f_url = pd.read_parquet(proc_dir / "features_url.parquet").drop(columns=["record_id"])
    f_inf = pd.read_parquet(proc_dir / "features_infra.parquet").drop(columns=["record_id"])
    f_tmp = pd.read_parquet(proc_dir / "features_temporal.parquet").drop(columns=["record_id"])
    emb = np.load(emb_dir / "sbert_unified.npy")

    url_art = joblib.load(models_dir / "url_clf.joblib")
    txt_art = joblib.load(models_dir / "text_clf.joblib")
    soc_art = joblib.load(models_dir / "social_clf.joblib")
    anom_art = joblib.load(models_dir / "anomaly.joblib")

    n = len(df)
    p_url = np.zeros(n, dtype=float)
    has_url = (df["url"].notna() & (df["url"].astype(str).str.strip() != "")).to_numpy()
    if has_url.any():
        X_u = pd.concat([f_url, f_inf], axis=1)[url_art["feature_columns"]].iloc[has_url]
        p_url[has_url] = url_art["model"].predict_proba(X_u)[:, 1]

    # Text model malicious prob = 1 - P(normal)
    sbert_coarse = txt_art["sbert_coarse"]
    normal_idx = list(sbert_coarse.classes_).index("normal")
    p_txt = 1.0 - sbert_coarse.predict_proba(emb)[:, normal_idx]
    pred_cat = txt_art["sbert_fine"].predict(emb)

    # Social model prob
    p_soc = np.zeros(n, dtype=float)
    soc_feats = pd.read_parquet(proc_dir / "features_social.parquet")
    soc_map = dict(zip(soc_feats["record_id"], soc_art["model"].predict_proba(soc_feats[soc_art["feature_columns"]])[:, 1]))
    is_soc = (df["modality"] == "social_account").to_numpy()
    p_soc[is_soc] = df.loc[is_soc, "record_id"].map(soc_map).fillna(0.0).to_numpy()

    # Anomaly score
    X_a = pd.concat([f_inf, f_tmp], axis=1)[anom_art["feature_columns"]]
    raw_a = -anom_art["model"].decision_function(X_a)
    anom_score = np.clip((raw_a - anom_art["s_min"]) / max(1e-9, anom_art["s_max"] - anom_art["s_min"]), 0.0, 1.0)

    X_fuse = np.column_stack([p_url, p_txt, p_soc, anom_score, has_url.astype(float), is_soc.astype(float)])
    y = (df["label_binary"] == "malicious").astype(int).to_numpy()
    va = (splits["split"] == "val").to_numpy()
    te = (splits["split"] == "test").to_numpy()

    fuse_clf = LogisticRegression(random_state=seed)
    fuse_clf.fit(X_fuse[va], y[va])
    threat_score = fuse_clf.predict_proba(X_fuse)[:, 1]
    thr = float(cfg["models"]["fusion"]["threshold"])
    is_threat = (threat_score >= thr).astype(int)

    overall = {
        "precision": float(precision_score(y[te], is_threat[te], zero_division=0)),
        "recall": float(recall_score(y[te], is_threat[te], zero_division=0)),
        "f1": float(f1_score(y[te], is_threat[te], zero_division=0)),
        "roc_auc": float(roc_auc_score(y[te], threat_score[te])),
    }
    by_mod = {}
    for mod in df["modality"].unique():
        m_te = te & (df["modality"] == mod).to_numpy()
        if m_te.sum() > 0:
            by_mod[mod] = {
                "count": int(m_te.sum()),
                "precision": float(precision_score(y[m_te], is_threat[m_te], zero_division=0)),
                "recall": float(recall_score(y[m_te], is_threat[m_te], zero_division=0)),
                "f1": float(f1_score(y[m_te], is_threat[m_te], zero_division=0)),
            }

    joblib.dump({"model": fuse_clf, "threshold": thr}, models_dir / "fusion.joblib")
    preds_df = pd.DataFrame({
        "record_id": df["record_id"],
        "p_url": p_url,
        "p_text": p_txt,
        "p_social": p_soc,
        "anomaly_score": anom_score,
        "threat_score": threat_score,
        "is_threat": is_threat,
        "pred_category": pred_cat,
    })
    preds_df.to_parquet(proc_dir / "predictions.parquet", index=False)

    metrics = {"overall_test": overall, "by_modality_test": by_mod}
    with open(metrics_dir / "threat_identification.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Fusion test P=%.4f R=%.4f F1=%.4f AUC=%.4f", overall["precision"], overall["recall"], overall["f1"], overall["roc_auc"])
    return metrics


if __name__ == "__main__":
    run_fusion()
