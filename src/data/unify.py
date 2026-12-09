"""Unify real public datasets and synthetic records into unified.parquet."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tldextract

from src.data.synthetic import enrich_real_records, generate_synthetic_dataset
from src.utils.config import load_config, resolve_path, set_global_seed
from src.utils.logging_utils import get_logger

logger = get_logger("src.data.unify")


def _stratified_sample(df: pd.DataFrame, label_col: str, max_n: int, seed: int) -> pd.DataFrame:
    if len(df) <= max_n:
        return df.copy()
    return (
        df.groupby(label_col, group_keys=False)
        .apply(lambda g: g.sample(n=max(1, int(round(max_n * len(g) / len(df)))), random_state=seed))
        .reset_index(drop=True)
    )


def _extract_domain(url: str | None) -> str | None:
    if not url or not isinstance(url, str):
        return None
    ext = tldextract.extract(url)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return None


def _load_phiusiil(raw_dir: Path, max_n: int, seed: int) -> pd.DataFrame:
    p = raw_dir / "phiusiil" / "phiusiil.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df = _stratified_sample(df, "label", max_n, seed)
    # In PhiUSIIL: label==1 is legitimate, label==0 is phishing
    is_benign = df["label"] == 1
    out = pd.DataFrame({
        "record_id": [f"phi_{i:06d}" for i in range(len(df))],
        "source_dataset": "phiusiil",
        "modality": "url",
        "raw_text": df["Title"].fillna("").astype(str),
        "url": df["URL"].astype(str),
        "domain": df["Domain"].astype(str).str.lower(),
        "label_binary": np.where(is_benign, "benign", "malicious"),
        "label_category": np.where(is_benign, "benign", "phishing"),
        "brand_target": None,
    })
    return out


def _load_scam_spam(raw_dir: Path, max_n: int, seed: int) -> pd.DataFrame:
    p = raw_dir / "scam_spam" / "scam_spam.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df = _stratified_sample(df, "is_spam", max_n, seed)
    is_mal = df["is_spam"] == 1
    out = pd.DataFrame({
        "record_id": [f"scam_{i:06d}" for i in range(len(df))],
        "source_dataset": "scam_spam",
        "modality": "message",
        "raw_text": df["text"].fillna("").astype(str).str.slice(0, 1500),
        "url": None,
        "domain": None,
        "label_binary": np.where(is_mal, "malicious", "benign"),
        "label_category": np.where(is_mal, "sms_spam_smishing", "benign"),
        "brand_target": None,
    })
    return out


def _load_job_scams(raw_dir: Path, max_n: int, seed: int) -> pd.DataFrame:
    p = raw_dir / "job_scams" / "job_scams.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df = _stratified_sample(df, "label", max_n, seed)
    is_mal = df["label"].isin(["fraudulent", "suspicious"])
    out = pd.DataFrame({
        "record_id": [f"job_{i:06d}" for i in range(len(df))],
        "source_dataset": "job_scams",
        "modality": "ad",
        "raw_text": df["text"].fillna("").astype(str).str.slice(0, 1500),
        "url": None,
        "domain": None,
        "label_binary": np.where(is_mal, "malicious", "benign"),
        "label_category": np.where(is_mal, "fake_job_internship_scam", "benign"),
        "brand_target": None,
    })
    return out


def _load_insta_bot(raw_dir: Path, processed_dir: Path, max_n: int, seed: int) -> pd.DataFrame:
    p = raw_dir / "insta_bot" / "insta_bot.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df = _stratified_sample(df, "fake", max_n, seed)
    df = df.copy()
    df["record_id"] = [f"insta_{i:06d}" for i in range(len(df))]
    df.to_parquet(processed_dir / "social_accounts.parquet", index=False)

    is_mal = df["fake"] == 1
    raw_text = (
        "Instagram account: followers="
        + df["#followers"].astype(str)
        + ", follows="
        + df["#follows"].astype(str)
        + ", posts="
        + df["#posts"].astype(str)
        + ", bio_len="
        + df["description length"].astype(str)
    )
    out = pd.DataFrame({
        "record_id": df["record_id"],
        "source_dataset": "insta_bot",
        "modality": "social_account",
        "raw_text": raw_text,
        "url": None,
        "domain": None,
        "label_binary": np.where(is_mal, "malicious", "benign"),
        "label_category": np.where(is_mal, "social_bot", "benign"),
        "brand_target": None,
    })
    return out


def run_unify() -> pd.DataFrame:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    max_n = int(cfg["data"]["max_samples_per_dataset"])

    real_frames = [
        _load_phiusiil(raw_dir, max_n, seed),
        _load_scam_spam(raw_dir, max_n, seed),
        _load_job_scams(raw_dir, max_n, seed),
        _load_insta_bot(raw_dir, processed_dir, max_n, seed),
    ]
    real_frames = [f for f in real_frames if not f.empty]
    real_df = pd.concat(real_frames, ignore_index=True)
    real_enriched = enrich_real_records(real_df, cfg)

    syn_df = generate_synthetic_dataset(cfg)
    unified = pd.concat([real_enriched, syn_df], ignore_index=True)

    out_path = processed_dir / "unified.parquet"
    unified.to_parquet(out_path, index=False)

    logger.info("Saved unified dataset: %s (%d rows)", out_path, len(unified))
    print("\n=== UNIFIED DATASET SUMMARY ===")
    print("Total rows:", len(unified))
    print("By source:\n", unified["source_dataset"].value_counts().to_string())
    print("\nBy modality:\n", unified["modality"].value_counts().to_string())
    print("\nBy category:\n", unified["label_category"].value_counts().to_string())
    n_camps = unified["campaign_id_truth"].dropna().nunique()
    pct_syn = 100.0 * (unified["source_dataset"].str.startswith("synthetic").mean())
    print(f"\nPlanted campaigns: {n_camps} | Fully synthetic records: {pct_syn:.1f}% (all records have synthetic temporal/infra enrichment flagged in is_synthetic_field)")
    return unified


if __name__ == "__main__":
    run_unify()
