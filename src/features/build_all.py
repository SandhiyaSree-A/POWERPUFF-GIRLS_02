"""Build and persist all feature families + cached SBERT embeddings."""
from __future__ import annotations

import pandas as pd

from src.features.infra_features import InfraFeatureExtractor
from src.features.social_features import SocialFeatureExtractor
from src.features.temporal_features import TemporalFeatureExtractor
from src.features.text_features import TextFeatureExtractor, compute_or_load_sbert_embeddings
from src.features.url_features import URLFeatureExtractor
from src.utils.config import load_config, resolve_path, set_global_seed
from src.utils.logging_utils import get_logger

logger = get_logger("src.features.build_all")

EXCLUDED_LEAKAGE_COLS = [
    "label_binary",
    "label_category",
    "campaign_id_truth",
    "is_synthetic_field",
]


def run_build_features() -> None:
    cfg = load_config()
    set_global_seed(int(cfg["project"]["seed"]))
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    emb_dir = resolve_path(cfg["paths"]["embeddings_cache"])
    emb_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(processed_dir / "unified.parquet")
    logger.info("Loaded unified.parquet: %d rows", len(df))

    url_feats = URLFeatureExtractor().fit_transform(df)
    url_feats.insert(0, "record_id", df["record_id"])
    url_feats.to_parquet(processed_dir / "features_url.parquet", index=False)

    txt_feats = TextFeatureExtractor().fit_transform(df)
    txt_feats.insert(0, "record_id", df["record_id"])
    txt_feats.to_parquet(processed_dir / "features_text.parquet", index=False)

    infra_feats = InfraFeatureExtractor().fit_transform(df)
    infra_feats.insert(0, "record_id", df["record_id"])
    infra_feats.to_parquet(processed_dir / "features_infra.parquet", index=False)

    temp_feats = TemporalFeatureExtractor().fit_transform(df)
    temp_feats.insert(0, "record_id", df["record_id"])
    temp_feats.to_parquet(processed_dir / "features_temporal.parquet", index=False)

    soc_path = processed_dir / "social_accounts.parquet"
    if soc_path.exists():
        soc_raw = pd.read_parquet(soc_path)
        soc_feats = SocialFeatureExtractor().fit_transform(soc_raw)
        soc_feats.insert(0, "record_id", soc_raw["record_id"])
        soc_feats.to_parquet(processed_dir / "features_social.parquet", index=False)

    logger.info("Computing/loading SBERT embeddings (%s)...", cfg["models"]["sbert_model"])
    emb = compute_or_load_sbert_embeddings(
        df["raw_text"].fillna("").astype(str).tolist(),
        model_name=cfg["models"]["sbert_model"],
        cache_path=emb_dir / "sbert_unified.npy",
    )
    logger.info("SBERT embeddings ready: shape=%s", emb.shape)


if __name__ == "__main__":
    run_build_features()
