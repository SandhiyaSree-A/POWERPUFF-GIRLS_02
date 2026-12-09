"""Anti-leakage split tests."""
from __future__ import annotations

import pandas as pd

from src.data.split import compute_splits


def test_no_domain_or_campaign_leakage():
    df = pd.DataFrame({
        "record_id": [f"r{i}" for i in range(70)],
        "domain": [f"d{i // 2}.com" for i in range(70)],
        "campaign_id_truth": [f"C{i // 10}" if i < 30 else None for i in range(70)],
        "label_binary": ["malicious" if i % 2 == 0 else "benign" for i in range(70)],
        "first_seen": pd.date_range("2026-06-01", periods=70, freq="D").astype(str),
    })
    sp = compute_splits(df, seed=42)
    merged = df.merge(sp, on="record_id")

    train_doms = set(merged.loc[merged["split"] == "train", "domain"].dropna())
    test_doms = set(merged.loc[merged["split"] == "test", "domain"].dropna())
    assert train_doms.isdisjoint(test_doms)

    train_camps = set(merged.loc[merged["split"] == "train", "campaign_id_truth"].dropna())
    test_camps = set(merged.loc[merged["split"] == "test", "campaign_id_truth"].dropna())
    assert train_camps.isdisjoint(test_camps)
