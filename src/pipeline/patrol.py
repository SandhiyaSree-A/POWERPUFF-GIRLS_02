"""Task 14a: End-to-end digital patrol pipeline for streaming/batch items."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.infra_features import InfraFeatureExtractor
from src.features.temporal_features import TemporalFeatureExtractor
from src.features.url_features import extract_single_url_features
from src.utils.config import load_config, resolve_path


class PatrolEngine:
    """Loads trained models and scores incoming items end-to-end."""

    def __init__(self) -> None:
        self.cfg = load_config()
        models_dir = resolve_path(self.cfg["paths"]["models_dir"])
        self.url_art = joblib.load(models_dir / "url_clf.joblib")
        self.txt_art = joblib.load(models_dir / "text_clf.joblib")
        self.anom_art = joblib.load(models_dir / "anomaly.joblib")
        self.fuse_art = joblib.load(models_dir / "fusion.joblib")
        self.sbert_model = None

    def _get_sbert(self):
        if self.sbert_model is None:
            import os
            os.environ["HF_HUB_OFFLINE"] = "1"
            from sentence_transformers import SentenceTransformer

            self.sbert_model = SentenceTransformer(
                self.cfg["models"]["sbert_model"],
                device="cpu",
                local_files_only=True,
                model_kwargs={"low_cpu_mem_usage": False},
            )
        return self.sbert_model

    def score_item(self, item: dict[str, Any], cached_emb: np.ndarray | None = None) -> dict[str, Any]:
        url = item.get("url")
        has_url = bool(url and isinstance(url, str) and url.strip())
        text = str(item.get("raw_text") or "").strip()
        if not text and has_url:
            text = str(url)

        if cached_emb is None:
            emb = self._get_sbert().encode([text or "empty"], normalize_embeddings=True)[0]
        else:
            emb = cached_emb

        row_df = pd.DataFrame([item])
        inf_df = InfraFeatureExtractor().fit(row_df).transform(row_df)
        tmp_df = TemporalFeatureExtractor().fit(row_df).transform(row_df)

        p_url = 0.0
        if has_url:
            u_dict = extract_single_url_features(url)
            u_feats = pd.DataFrame([u_dict])
            X_u = pd.concat([u_feats, inf_df.reset_index(drop=True)], axis=1)[self.url_art["feature_columns"]]
            p_url_model = float(self.url_art["model"].predict_proba(X_u)[0, 1])
            # Lexical URL risk for live URLs without infra metadata (typosquatting, misleading brand, suspicious keywords)
            is_typosquat = 0.70 <= u_dict["url_brand_fuzz_sim"] < 1.0
            lex_risk = min(1.0, 0.35 * float(is_typosquat) + 0.40 * u_dict["url_misleading_brand"] + 0.25 * u_dict["url_high_risk_tld"] + 0.15 * min(3.0, u_dict["url_suspicious_kw_count"]))
            p_url = max(p_url_model, lex_risk)

        sbert_coarse = self.txt_art["sbert_coarse"]
        normal_idx = list(sbert_coarse.classes_).index("normal")
        p_txt = float(1.0 - sbert_coarse.predict_proba(emb.reshape(1, -1))[0, normal_idx])
        pred_cat = str(self.txt_art["sbert_fine"].predict(emb.reshape(1, -1))[0])

        X_a = pd.concat([inf_df.reset_index(drop=True), tmp_df.reset_index(drop=True)], axis=1)[self.anom_art["feature_columns"]]
        raw_a = float(-self.anom_art["model"].decision_function(X_a)[0])
        anom_score = float(np.clip((raw_a - self.anom_art["s_min"]) / max(1e-9, self.anom_art["s_max"] - self.anom_art["s_min"]), 0.0, 1.0))

        X_f = np.array([[p_url, p_txt, 0.0, anom_score, float(has_url), 0.0]])
        threat_score = float(self.fuse_art["model"].predict_proba(X_f)[0, 1])
        is_threat = bool(threat_score >= self.fuse_art["threshold"])

        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "record_id": item.get("record_id", "live_item"),
            "url": url or "",
            "text_preview": text[:120],
            "threat_score": round(threat_score, 4),
            "is_threat": is_threat,
            "pred_category": pred_cat,
            "p_url": round(p_url, 4),
            "p_text": round(p_txt, 4),
            "anomaly_score": round(anom_score, 4),
            "risk_score": round(threat_score * 100.0, 2),
            "risk_tier": "Critical" if threat_score >= 0.80 else "High" if threat_score >= 0.60 else "Medium" if threat_score >= 0.35 else "Low",
        }
        if item.get("write_audit_log", False):
            log_dir = resolve_path(self.cfg["paths"]["artifacts_dir"]) / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            with open(log_dir / "patrol_audit.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(result) + "\n")
        return result
