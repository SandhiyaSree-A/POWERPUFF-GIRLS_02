"""Task 10: Ensemble campaign correlation engine + evaluation vs campaign_id_truth."""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, completeness_score, homogeneity_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

from src.campaign.cluster import run_hdbscan_clustering, run_louvain_communities
from src.campaign.graph_builder import build_entity_graph, export_graph
from src.campaign.similarity import find_similar_pairs
from src.utils.config import load_config, resolve_path, set_global_seed
from src.utils.logging_utils import get_logger

logger = get_logger("src.campaign.correlate")


def _pairwise_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute pairwise precision, recall, F1 on records with valid ground-truth/predicted clusters."""
    n = len(y_true)
    if n < 2:
        return {"pairwise_precision": 0.0, "pairwise_recall": 0.0, "pairwise_f1": 0.0}
    tp = fp = fn = 0
    # Vectorized per-item comparison (n is ~1.5k-3k for threat/eval subset, very fast)
    for i in range(n):
        same_t = (y_true[i + 1 :] == y_true[i]) & (y_true[i] != -1)
        same_p = (y_pred[i + 1 :] == y_pred[i]) & (y_pred[i] != -1)
        tp += int(np.sum(same_t & same_p))
        fp += int(np.sum((~same_t) & same_p))
        fn += int(np.sum(same_t & (~same_p)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"pairwise_precision": float(prec), "pairwise_recall": float(rec), "pairwise_f1": float(f1)}


def _eval_clustering(truth_series: pd.Series, pred_labels: np.ndarray) -> dict[str, float]:
    # Map truth strings to ints; None/NaN -> -1
    uniq = {v: idx for idx, v in enumerate(truth_series.dropna().unique())}
    y_true = np.array([uniq.get(v, -1) if pd.notna(v) else -1 for v in truth_series], dtype=int)
    valid = y_true != -1
    if valid.sum() < 2:
        return {"ari": 0.0, "nmi": 0.0, "homogeneity": 0.0, "completeness": 0.0, "pairwise_precision": 0.0, "pairwise_recall": 0.0, "pairwise_f1": 0.0}
    ari = float(adjusted_rand_score(y_true[valid], pred_labels[valid]))
    nmi = float(normalized_mutual_info_score(y_true[valid], pred_labels[valid]))
    hom = float(homogeneity_score(y_true[valid], pred_labels[valid]))
    comp = float(completeness_score(y_true[valid], pred_labels[valid]))
    prf = _pairwise_prf(y_true, pred_labels)
    return {"ari": ari, "nmi": nmi, "homogeneity": hom, "completeness": comp, **prf}


def run_correlate() -> dict[str, Any]:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    graphs_dir = resolve_path(cfg["paths"]["graphs_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    emb_dir = resolve_path(cfg["paths"]["embeddings_cache"])
    graphs_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(proc_dir / "unified.parquet")
    preds = pd.read_parquet(proc_dir / "predictions.parquet")
    f_inf = pd.read_parquet(proc_dir / "features_infra.parquet").drop(columns=["record_id"])
    f_tmp = pd.read_parquet(proc_dir / "features_temporal.parquet").drop(columns=["record_id"])
    emb = np.load(emb_dir / "sbert_unified.npy")

    # Filter to flagged threats + decoys for hard-negative evaluation
    work_mask = (preds["is_threat"] == 1) | (df["source_dataset"] == "synthetic_decoy")
    sub = df.loc[work_mask].reset_index(drop=True)
    sub_preds = preds.loc[work_mask].reset_index(drop=True)
    sub_emb = emb[work_mask.to_numpy()]
    sub_inf = StandardScaler().fit_transform(f_inf.loc[work_mask].to_numpy())
    sub_tmp = StandardScaler().fit_transform(f_tmp.loc[work_mask].to_numpy())

    # 1. Vector similarity (text-only)
    sim_pairs = find_similar_pairs(
        sub_emb,
        threshold=float(cfg["campaign"]["text_sim_threshold"]),
        max_neighbors=int(cfg["campaign"]["max_candidates_per_block"]),
    )

    # 2. Entity graph + Louvain
    G = build_entity_graph(sub, sim_pairs)
    louvain_labels = run_louvain_communities(G, sub["record_id"].tolist(), seed=seed)

    # 3. HDBSCAN on fused features
    fused_vec = np.hstack([sub_emb, 0.35 * sub_inf, 0.25 * sub_tmp])
    hdb_labels = run_hdbscan_clustering(
        fused_vec,
        min_cluster_size=int(cfg["campaign"]["hdbscan_min_cluster_size"]),
        min_samples=int(cfg["campaign"]["hdbscan_min_samples"]),
    )

    # 4. Infra-only baseline (group by ASN + NS)
    infra_key = sub["asn"].fillna("") + "|" + sub["nameserver"].fillna("")
    infra_codes, _ = pd.factorize(infra_key)

    # 5. Ensemble: require >= 2 independent signals agreeing
    # Group by (hdb_label, louvain_label) when hdb_label != -1, and verify >=2 signals
    sim_adj: dict[int, set[int]] = {}
    for i, j, _ in sim_pairs:
        sim_adj.setdefault(i, set()).add(j)
        sim_adj.setdefault(j, set()).add(i)

    ensemble_labels = np.full(len(sub), -1, dtype=int)
    campaigns_out: list[dict[str, Any]] = []
    camp_counter = 0

    for h_lbl in set(hdb_labels):
        if h_lbl == -1:
            continue
        idxs = np.where(hdb_labels == h_lbl)[0]
        if len(idxs) < 3:
            continue

        # Check independent signals within this cluster
        signals_fired: list[str] = ["hdbscan_fused_cluster"]
        has_sim = any(len(sim_adj.get(int(i), set()) & set(idxs)) > 0 for i in idxs)
        if has_sim:
            signals_fired.append("content_similarity")
        top_asn = sub.iloc[idxs]["asn"].dropna().value_counts()
        if len(top_asn) > 0 and top_asn.iloc[0] >= max(2, int(0.4 * len(idxs))):
            signals_fired.append("shared_infra_asn")
        top_ns = sub.iloc[idxs]["nameserver"].dropna().value_counts()
        if len(top_ns) > 0 and top_ns.iloc[0] >= max(2, int(0.4 * len(idxs))):
            signals_fired.append("shared_infra_ns")
        top_brand = sub.iloc[idxs]["brand_target"].dropna().value_counts()
        if len(top_brand) > 0 and top_brand.iloc[0] >= max(2, int(0.4 * len(idxs))):
            signals_fired.append("shared_brand_target")
        top_louv = Counter(louvain_labels[idxs]).most_common(1)[0]
        if top_louv[0] != -1 and top_louv[1] >= max(2, int(0.5 * len(idxs))):
            signals_fired.append("graph_louvain_community")

        if len(signals_fired) >= int(cfg["campaign"]["min_independent_signals"]):
            camp_counter += 1
            cid = f"CAND_CAMP_{camp_counter:03d}"
            ensemble_labels[idxs] = camp_counter
            c_rows = sub.iloc[idxs]
            campaigns_out.append({
                "candidate_campaign_id": cid,
                "status": "candidate",
                "size": int(len(idxs)),
                "member_record_ids": c_rows["record_id"].tolist(),
                "first_seen": str(c_rows["first_seen"].min()),
                "last_seen": str(c_rows["last_seen"].max()),
                "signals_fired": signals_fired,
                "brand_targets": c_rows["brand_target"].dropna().value_counts().to_dict(),
                "category_distribution": c_rows["label_category"].value_counts().to_dict(),
                "mean_threat_score": float(sub_preds.iloc[idxs]["threat_score"].mean()),
                "shared_asns": c_rows["asn"].dropna().value_counts().head(3).to_dict(),
                "shared_nameservers": c_rows["nameserver"].dropna().value_counts().head(3).to_dict(),
                "evidence_snippets": [
                    {
                        "record_id": str(r["record_id"]),
                        "source_dataset": str(r["source_dataset"]),
                        "snippet": str(r["raw_text"])[:160],
                    }
                    for _, r in c_rows.head(3).iterrows()
                ],
            })

    export_graph(G, graphs_dir / "campaigns_graph.graphml", graphs_dir / "campaigns_graph.html")
    with open(graphs_dir / "campaigns.json", "w", encoding="utf-8") as f:
        json.dump(campaigns_out, f, indent=2)

    assign_df = pd.DataFrame({
        "record_id": sub["record_id"],
        "candidate_campaign_id": [f"CAND_CAMP_{lbl:03d}" if lbl > 0 else None for lbl in ensemble_labels],
    })
    assign_df.to_parquet(proc_dir / "campaign_assignments.parquet", index=False)

    # Evaluation & ablation
    ablation = {
        "infra_only": _eval_clustering(sub["campaign_id_truth"], infra_codes),
        "graph_louvain_only": _eval_clustering(sub["campaign_id_truth"], louvain_labels),
        "hdbscan_fused": _eval_clustering(sub["campaign_id_truth"], hdb_labels),
        "ensemble_multi_signal": _eval_clustering(sub["campaign_id_truth"], ensemble_labels),
    }
    metrics = {
        "n_evaluated_records": int(len(sub)),
        "n_candidate_campaigns": len(campaigns_out),
        "ablation": ablation,
    }
    with open(metrics_dir / "campaign_correlation.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info(
        "Discovered %d candidate campaigns | Ensemble ARI=%.4f NMI=%.4f Pairwise-F1=%.4f",
        len(campaigns_out),
        ablation["ensemble_multi_signal"]["ari"],
        ablation["ensemble_multi_signal"]["nmi"],
        ablation["ensemble_multi_signal"]["pairwise_f1"],
    )
    return metrics


if __name__ == "__main__":
    run_correlate()
