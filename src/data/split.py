"""Anti-leakage grouped stratified split and time-based split."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils.config import load_config, resolve_path, set_global_seed
from src.utils.logging_utils import get_logger

logger = get_logger("src.data.split")


def compute_splits(df: pd.DataFrame, seed: int = 42, time_quantile: float = 0.75) -> pd.DataFrame:
    """Assign grouped stratified train/val/test and time-based historical/current splits."""
    rng = np.random.default_rng(seed)
    # Build leakage-free group key: campaign_id_truth > domain > record_id
    groups = df["record_id"].astype(str).copy()
    has_dom = df["domain"].notna() & (df["domain"].astype(str).str.strip() != "")
    groups = groups.where(~has_dom, "dom:" + df["domain"].astype(str).str.lower())
    has_camp = df["campaign_id_truth"].notna()
    groups = groups.where(~has_camp, "camp:" + df["campaign_id_truth"].astype(str))

    y = (df["label_binary"] == "malicious").astype(int)
    # 7-fold StratifiedGroupKFold -> 5 folds train (~71%), 1 fold val (~14%), 1 fold test (~14%)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    split_arr = np.empty(len(df), dtype=object)
    fold_ids = np.zeros(len(df), dtype=int)
    for f_idx, (_, test_idx) in enumerate(sgkf.split(df, y, groups)):
        fold_ids[test_idx] = f_idx

    split_arr[fold_ids <= 4] = "train"
    split_arr[fold_ids == 5] = "val"
    split_arr[fold_ids == 6] = "test"

    # Time-based split
    ts = pd.to_datetime(df["first_seen"], errors="coerce")
    cutoff = ts.quantile(time_quantile)
    time_split = np.where(ts <= cutoff, "historical", "current")

    return pd.DataFrame({
        "record_id": df["record_id"],
        "split": split_arr,
        "time_split": time_split,
        "group_key": groups,
    })


def run_split() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    df = pd.read_parquet(processed_dir / "unified.parquet")

    splits_df = compute_splits(df, seed=seed, time_quantile=float(cfg["splits"]["time_split_quantile"]))
    out_path = processed_dir / "splits.parquet"
    splits_df.to_parquet(out_path, index=False)

    logger.info("Saved splits to %s", out_path)
    print("Split counts:\n", splits_df["split"].value_counts().to_string())
    print("\nTime split counts:\n", splits_df["time_split"].value_counts().to_string())


if __name__ == "__main__":
    run_split()
