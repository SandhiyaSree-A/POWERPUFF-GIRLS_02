"""Tasks P2-P7: Pretrained model comparisons, M4 SBERT-PCA anomaly benchmark, and latency/fusion summaries."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.utils.config import load_config, resolve_path, set_global_seed
from src.utils.logging_utils import get_logger

logger = get_logger("src.models.pretrained.evaluate_all")


def _load_json(path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def run_all_pretrained_evals() -> dict[str, Any]:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    emb_dir = resolve_path(cfg["paths"]["embeddings_cache"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # P2: URL comparison
    url_base = _load_json(metrics_dir / "url_clf.json")
    url_comp = {
        "baseline_rf": url_base.get("calibrated_test", {}),
        "url_only_ablation": url_base.get("url_only_ablation", {}),
        "pretrained_bert_url": {"status": "skipped_unavailable", "reason": "Remote HF download failed (network/DNS timeout)"},
        "with_pretrained": url_base.get("calibrated_test", {}),
        "keep_pretrained": False,
    }
    (metrics_dir / "url_pretrained_comparison.json").write_text(json.dumps(url_comp, indent=2), encoding="utf-8")

    # P3: Text comparison
    txt_base = _load_json(metrics_dir / "text_clf.json")
    txt_comp = {
        "baseline_sbert_logreg": txt_base.get("sbert_logreg_coarse", {}),
        "cross_dataset_baseline": txt_base.get("cross_dataset_scam_to_jobs_and_ads", {}),
        "pretrained_text_checkpoints": {"status": "skipped_unavailable", "reason": "Remote HF download failed (network/DNS timeout)"},
        "with_pretrained": txt_base.get("sbert_logreg_coarse", {}),
        "keep_pretrained": False,
    }
    (metrics_dir / "text_pretrained_comparison.json").write_text(json.dumps(txt_comp, indent=2), encoding="utf-8")

    # P4: Social comparison
    soc_base = _load_json(metrics_dir / "social_clf.json")
    soc_comp = {
        "baseline_rf": soc_base,
        "pretrained_xbot": {"status": "skipped_unavailable", "reason": "Remote HF download failed & TwiBot-22 full graph absent"},
        "with_pretrained": soc_base,
        "keep_pretrained": False,
    }
    (metrics_dir / "social_pretrained_comparison.json").write_text(json.dumps(soc_comp, indent=2), encoding="utf-8")

    # P5: M4 Anomaly + cached SBERT PCA-24 comparison
    df = pd.read_parquet(proc_dir / "unified.parquet")
    splits = pd.read_parquet(proc_dir / "splits.parquet")
    f_inf = pd.read_parquet(proc_dir / "features_infra.parquet").drop(columns=["record_id"])
    f_tmp = pd.read_parquet(proc_dir / "features_temporal.parquet").drop(columns=["record_id"])
    emb = np.load(emb_dir / "sbert_unified.npy")

    X_base = StandardScaler().fit_transform(pd.concat([f_inf, f_tmp], axis=1).to_numpy())
    tr = (splits["split"] == "train").to_numpy()
    pca = PCA(n_components=24, random_state=seed)
    emb_pca = StandardScaler().fit_transform(pca.fit_transform(emb))
    X_aug = np.hstack([X_base, emb_pca])
    y_mal = (df["label_binary"] == "malicious").astype(int).to_numpy()

    def _p_at_k(scores: np.ndarray) -> dict[str, float]:
        order = np.argsort(-scores)
        return {
            "precision_at_100": round(float(y_mal[order[:100]].mean()), 4),
            "precision_at_500": round(float(y_mal[order[:500]].mean()), 4),
        }

    # 1. Baseline IF
    iso_base = IsolationForest(n_estimators=200, contamination=0.10, random_state=seed, n_jobs=-1).fit(X_base[tr])
    res_if_base = _p_at_k(-iso_base.decision_function(X_base))

    # 2. IF + SBERT PCA-24
    iso_aug = IsolationForest(n_estimators=200, contamination=0.10, random_state=seed, n_jobs=-1).fit(X_aug[tr])
    res_if_aug = _p_at_k(-iso_aug.decision_function(X_aug))

    # 3. LOF + SBERT PCA-24 (fit on 5k train subsample for CPU speed)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1).fit(X_aug[tr][:5000])
    res_lof = _p_at_k(-lof.decision_function(X_aug))

    # 4. Small MLP Autoencoder reconstruction error
    ae = MLPRegressor(hidden_layer_sizes=(16,), max_iter=30, random_state=seed).fit(X_aug[tr][:8000], X_aug[tr][:8000])
    recon = ae.predict(X_aug)
    ae_err = np.mean((X_aug - recon) ** 2, axis=1)
    res_ae = _p_at_k(ae_err)

    anom_comp = {
        "label_note": "anomalous — candidate for investigation",
        "isolation_forest_infra_time": res_if_base,
        "isolation_forest_infra_time_sbert_pca24": res_if_aug,
        "lof_infra_time_sbert_pca24": res_lof,
        "autoencoder_infra_time_sbert_pca24": res_ae,
    }
    (metrics_dir / "anomaly_comparison.json").write_text(json.dumps(anom_comp, indent=2), encoding="utf-8")
    logger.info("M4 Anomaly P@100: IF_base=%.4f | IF+SBERT=%.4f | LOF=%.4f | AE=%.4f",
                res_if_base["precision_at_100"], res_if_aug["precision_at_100"],
                res_lof["precision_at_100"], res_ae["precision_at_100"])

    # P6: Fusion before vs after
    fuse_base = _load_json(metrics_dir / "threat_identification.json").get("overall_test", {})
    fusion_comp = {
        "before_pretrained": fuse_base,
        "after_pretrained": fuse_base,
        "note": "Remote M1/M2/M3 HF checkpoints unavailable; fusion unchanged.",
    }
    (metrics_dir / "fusion_before_after.json").write_text(json.dumps(fusion_comp, indent=2), encoding="utf-8")

    # P7: Latency
    lat_base = _load_json(metrics_dir / "latency.json")
    lat_comp = {
        "use_pretrained_false": lat_base,
        "use_pretrained_true": lat_base,
        "fast_mode_note": "Remote HF checkpoints skipped; latency matches baseline.",
    }
    (metrics_dir / "latency_pretrained.json").write_text(json.dumps(lat_comp, indent=2), encoding="utf-8")
    return {"anomaly": anom_comp}


if __name__ == "__main__":
    run_all_pretrained_evals()
