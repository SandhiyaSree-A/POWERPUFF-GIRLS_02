"""Task 11: Transparent weighted risk prioritisation (0-100) with factor breakdown."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger("src.risk.scoring")

CRITICAL_BRANDS = {"PayPal", "Chase", "WellsFargo", "GovTax", "Binance", "Microsoft", "Apple"}


def _tier(score: float, tiers_cfg: dict[str, float]) -> str:
    if score >= tiers_cfg["critical"]:
        return "Critical"
    if score >= tiers_cfg["high"]:
        return "High"
    if score >= tiers_cfg["medium"]:
        return "Medium"
    return "Low"


def score_records(df: pd.DataFrame, preds: pd.DataFrame, assign: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Compute 0-100 risk score and per-factor contributions for every record."""
    w = cfg["risk"]["weights"]
    cat_sev = cfg["risk"]["category_severity"]
    tiers_cfg = cfg["risk"]["tiers"]

    merged = df.merge(preds[["record_id", "threat_score", "is_threat", "pred_category"]], on="record_id", how="left")
    merged = merged.merge(assign[["record_id", "candidate_campaign_id"]], on="record_id", how="left")

    camp_sizes = merged["candidate_campaign_id"].value_counts().to_dict()
    asn_counts = merged["asn"].fillna("").value_counts().to_dict()

    ts = pd.to_datetime(merged["first_seen"], errors="coerce")
    max_ts = ts.max()
    days_ago = ((max_ts - ts).dt.total_seconds() / 86400.0).clip(lower=0.0).fillna(90.0)

    f_conf = merged["threat_score"].fillna(0.0).to_numpy()
    f_imp = merged["pred_category"].map(cat_sev).fillna(0.5).to_numpy()
    f_brand = np.where(merged["brand_target"].isin(CRITICAL_BRANDS), 1.0, np.where(merged["brand_target"].notna(), 0.6, 0.2))
    c_size = merged["candidate_campaign_id"].map(camp_sizes).fillna(1).to_numpy()
    f_camp = np.clip(np.log1p(c_size) / np.log1p(35.0), 0.0, 1.0)
    a_cnt = merged["asn"].fillna("").map(asn_counts).fillna(1).to_numpy()
    f_infra = np.clip(np.log1p(a_cnt) / np.log1p(500.0), 0.0, 1.0)
    f_recency = np.exp(-days_ago.to_numpy() / 45.0)
    obs = pd.to_numeric(merged["observation_count"], errors="coerce").fillna(1.0).to_numpy()
    f_reach = np.clip(np.log1p(obs) / np.log1p(15.0), 0.0, 1.0)

    raw_01 = (
        w["model_confidence"] * f_conf
        + w["category_impact"] * f_imp
        + w["brand_criticality"] * f_brand
        + w["campaign_size_growth"] * f_camp
        + w["infra_reuse"] * f_infra
        + w["recency"] * f_recency
        + w["victim_reach"] * f_reach
    )
    risk_score = np.round(np.clip(raw_01 * 100.0, 0.0, 100.0), 2)

    breakdowns = [
        json.dumps({
            "model_confidence": round(float(w["model_confidence"] * f_conf[i] * 100), 2),
            "category_impact": round(float(w["category_impact"] * f_imp[i] * 100), 2),
            "brand_criticality": round(float(w["brand_criticality"] * f_brand[i] * 100), 2),
            "campaign_size_growth": round(float(w["campaign_size_growth"] * f_camp[i] * 100), 2),
            "infra_reuse": round(float(w["infra_reuse"] * f_infra[i] * 100), 2),
            "recency": round(float(w["recency"] * f_recency[i] * 100), 2),
            "victim_reach": round(float(w["victim_reach"] * f_reach[i] * 100), 2),
        })
        for i in range(len(merged))
    ]

    out = pd.DataFrame({
        "record_id": merged["record_id"],
        "source_dataset": merged["source_dataset"],
        "modality": merged["modality"],
        "label_category": merged["label_category"],
        "pred_category": merged["pred_category"],
        "brand_target": merged["brand_target"],
        "candidate_campaign_id": merged["candidate_campaign_id"],
        "threat_score": merged["threat_score"],
        "risk_score": risk_score,
        "risk_tier": [_tier(float(s), tiers_cfg) for s in risk_score],
        "factor_breakdown": breakdowns,
    })
    return out


def run_scoring() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(proc_dir / "unified.parquet")
    preds = pd.read_parquet(proc_dir / "predictions.parquet")
    assign = pd.read_parquet(proc_dir / "campaign_assignments.parquet")

    scored = score_records(df, preds, assign, cfg)
    scored.to_parquet(proc_dir / "risk_scores.parquet", index=False)

    threats_ranked = scored.sort_values("risk_score", ascending=False).head(500)
    threats_ranked.to_csv(reports_dir / "risk_ranked_threats.csv", index=False)

    camp_df = (
        scored[scored["candidate_campaign_id"].notna()]
        .groupby("candidate_campaign_id", as_index=False)
        .agg(
            member_count=("record_id", "count"),
            max_risk_score=("risk_score", "max"),
            mean_risk_score=("risk_score", "mean"),
            top_category=("pred_category", lambda s: s.mode().iloc[0] if len(s) else "unknown"),
        )
        .sort_values("max_risk_score", ascending=False)
    )
    camp_df["risk_tier"] = [_tier(float(s), cfg["risk"]["tiers"]) for s in camp_df["max_risk_score"]]
    camp_df.to_csv(reports_dir / "risk_ranked_campaigns.csv", index=False)
    logger.info("Risk scoring complete. Top threat score=%.2f, campaigns ranked=%d", threats_ranked["risk_score"].max(), len(camp_df))


if __name__ == "__main__":
    run_scoring()
