"""Task 11b: Risk-ranking evaluation (NDCG@k, Spearman rho, Top-k precision vs baseline)."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score

from src.utils.config import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger("src.risk.ranking_eval")


def run_ranking_eval() -> dict[str, Any]:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(proc_dir / "unified.parquet")
    risk = pd.read_parquet(proc_dir / "risk_scores.parquet")
    merged = df.merge(risk[["record_id", "risk_score", "threat_score"]], on="record_id")

    # Reference severity rubric (ground-truth category severity + campaign membership + obs count)
    cat_sev = cfg["risk"]["category_severity"]
    camp_sizes = merged["campaign_id_truth"].value_counts().to_dict()
    ref_sev = (
        merged["label_category"].map(cat_sev).fillna(0.0) * 60.0
        + merged["campaign_id_truth"].map(camp_sizes).fillna(0.0).clip(upper=35.0)
        + pd.to_numeric(merged["observation_count"], errors="coerce").fillna(1.0).clip(upper=10.0) * 0.5
    ).to_numpy()

    y_true_rel = np.array([ref_sev])
    y_risk = np.array([merged["risk_score"].to_numpy()])
    y_base = np.array([merged["threat_score"].to_numpy()])

    rho_risk, _ = spearmanr(ref_sev, merged["risk_score"])
    rho_base, _ = spearmanr(ref_sev, merged["threat_score"])

    is_high_sev = (ref_sev >= np.percentile(ref_sev, 90)).astype(int)
    top20_risk = np.argsort(-merged["risk_score"].to_numpy())[:20]
    top20_base = np.argsort(-merged["threat_score"].to_numpy())[:20]

    metrics = {
        "risk_model": {
            "ndcg_at_10": float(ndcg_score(y_true_rel, y_risk, k=10)),
            "ndcg_at_20": float(ndcg_score(y_true_rel, y_risk, k=20)),
            "spearman_rho": float(rho_risk),
            "top_20_precision": float(is_high_sev[top20_risk].mean()),
        },
        "confidence_only_baseline": {
            "ndcg_at_10": float(ndcg_score(y_true_rel, y_base, k=10)),
            "ndcg_at_20": float(ndcg_score(y_true_rel, y_base, k=20)),
            "spearman_rho": float(rho_base),
            "top_20_precision": float(is_high_sev[top20_base].mean()),
        },
    }
    with open(metrics_dir / "risk_ranking.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info(
        "Risk ranking NDCG@20=%.4f (baseline=%.4f) | Spearman=%.4f (baseline=%.4f)",
        metrics["risk_model"]["ndcg_at_20"],
        metrics["confidence_only_baseline"]["ndcg_at_20"],
        metrics["risk_model"]["spearman_rho"],
        metrics["confidence_only_baseline"]["spearman_rho"],
    )
    return metrics


if __name__ == "__main__":
    run_ranking_eval()
