"""Task 12: Emerging threat trend detection (weekly series, z-score/EWMA, term burst, new clusters)."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.config import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger("src.trends.emerging")


def run_emerging_trends() -> dict[str, Any]:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(proc_dir / "unified.parquet")
    splits = pd.read_parquet(proc_dir / "splits.parquet")
    preds = pd.read_parquet(proc_dir / "predictions.parquet")
    assign = pd.read_parquet(proc_dir / "campaign_assignments.parquet")

    merged = (
        df.merge(splits[["record_id", "time_split"]], on="record_id")
        .merge(preds[["record_id", "is_threat", "pred_category"]], on="record_id")
        .merge(assign[["record_id", "candidate_campaign_id"]], on="record_id", how="left")
    )
    threats = merged[merged["is_threat"] == 1].copy()
    threats["ts"] = pd.to_datetime(threats["first_seen"], errors="coerce")
    threats["week"] = threats["ts"].dt.to_period("W").apply(lambda p: p.start_time)

    # Weekly category time series
    weekly = (
        threats.groupby(["week", "pred_category"], as_index=False)
        .agg(count=("record_id", "count"))
        .sort_values(["pred_category", "week"])
    )
    weekly["ewma"] = weekly.groupby("pred_category")["count"].transform(lambda s: s.ewm(alpha=float(cfg["trends"]["ewma_alpha"])).mean())
    weekly["zscore"] = weekly.groupby("pred_category")["count"].transform(lambda s: (s - s.mean()) / max(1e-6, s.std()))
    weekly["is_spike"] = weekly["zscore"] >= float(cfg["trends"]["zscore_threshold"])
    weekly.to_parquet(art_dir / "trends.parquet", index=False)

    # Emerging categories: current vs historical growth
    hist_cnt = threats[threats["time_split"] == "historical"]["pred_category"].value_counts()
    curr_cnt = threats[threats["time_split"] == "current"]["pred_category"].value_counts()
    emerging_cats = []
    for cat in curr_cnt.index:
        c = int(curr_cnt.get(cat, 0))
        h = int(hist_cnt.get(cat, 0)) / 3.0  # normalize 75/25 split ratio
        growth = (c - h) / max(1.0, h)
        if c >= int(cfg["trends"]["min_recent_count"]) and growth >= float(cfg["trends"]["min_growth_rate"]):
            emerging_cats.append({"category": cat, "current_count": c, "norm_hist_count": round(h, 1), "growth_rate": round(growth, 3)})

    # TF-IDF term burst
    hist_texts = threats[threats["time_split"] == "historical"]["raw_text"].fillna("").astype(str).tolist()
    curr_texts = threats[threats["time_split"] == "current"]["raw_text"].fillna("").astype(str).tolist()
    burst_terms: list[dict[str, Any]] = []
    if hist_texts and curr_texts:
        vec = TfidfVectorizer(max_features=2000, stop_words="english")
        H = vec.fit_transform(hist_texts).mean(axis=0).A1
        C = vec.transform(curr_texts).mean(axis=0).A1
        ratio = (C + 1e-4) / (H + 1e-4)
        vocab = vec.get_feature_names_out()
        top_idx = np.argsort(-ratio)[:15]
        burst_terms = [{"term": str(vocab[i]), "burst_ratio": round(float(ratio[i]), 2)} for i in top_idx]

    # New candidate campaigns in current window
    hist_camps = set(threats[threats["time_split"] == "historical"]["candidate_campaign_id"].dropna())
    curr_camps = set(threats[threats["time_split"] == "current"]["candidate_campaign_id"].dropna())
    new_camps = sorted(curr_camps - hist_camps)

    # Evaluate against planted emerging campaigns (those whose first_seen is mostly in current)
    planted_curr = set(threats[(threats["time_split"] == "current") & (threats["campaign_id_truth"].notna())]["campaign_id_truth"].unique())
    planted_hist = set(threats[(threats["time_split"] == "historical") & (threats["campaign_id_truth"].notna())]["campaign_id_truth"].unique())
    true_emerging_camps = planted_curr - planted_hist
    detected_true = threats[threats["candidate_campaign_id"].isin(new_camps)]["campaign_id_truth"].dropna().unique()
    recall_emerging = len(set(detected_true) & true_emerging_camps) / max(1, len(true_emerging_camps))

    metrics = {
        "emerging_categories": emerging_cats,
        "top_burst_terms": burst_terms,
        "new_candidate_campaigns": new_camps,
        "n_new_candidate_campaigns": len(new_camps),
        "n_true_emerging_planted_campaigns": len(true_emerging_camps),
        "emerging_campaign_recall": round(float(recall_emerging), 4),
    }
    with open(metrics_dir / "emerging.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Emerging trends: %d new candidate campaigns, recall=%.4f", len(new_camps), recall_emerging)
    return metrics


if __name__ == "__main__":
    run_emerging_trends()
