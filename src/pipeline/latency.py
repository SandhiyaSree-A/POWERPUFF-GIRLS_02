"""Task 14b: CPU latency benchmark over >=1,000 items (cache ON vs cache OFF)."""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from src.pipeline.patrol import PatrolEngine
from src.utils.config import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger("src.pipeline.latency")


def run_latency_benchmark(n_items: int = 1000) -> dict[str, Any]:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    emb_dir = resolve_path(cfg["paths"]["embeddings_cache"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(proc_dir / "unified.parquet").head(n_items)
    emb = np.load(emb_dir / "sbert_unified.npy")[:n_items]
    engine = PatrolEngine()

    # Cache ON (1,000 items)
    lat_cached_ms: list[float] = []
    records = df.to_dict(orient="records")
    for i, rec in enumerate(records):
        t0 = time.perf_counter()
        engine.score_item(rec, cached_emb=emb[i])
        lat_cached_ms.append((time.perf_counter() - t0) * 1000.0)

    # Cache OFF (live SBERT encode on 50 items to keep CPU benchmark fast)
    lat_uncached_ms: list[float] = []
    for rec in records[:50]:
        t0 = time.perf_counter()
        engine.score_item(rec, cached_emb=None)
        lat_uncached_ms.append((time.perf_counter() - t0) * 1000.0)

    def _stats(arr: list[float]) -> dict[str, float]:
        a = np.array(arr)
        return {
            "mean_ms": round(float(np.mean(a)), 3),
            "median_ms": round(float(np.median(a)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
        }

    metrics = {
        "n_items_cached": len(lat_cached_ms),
        "n_items_uncached": len(lat_uncached_ms),
        "cache_on": _stats(lat_cached_ms),
        "cache_off": _stats(lat_uncached_ms),
    }
    with open(metrics_dir / "latency.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info(
        "Latency (cache ON, n=%d): mean=%.2fms median=%.2fms p95=%.2fms | (cache OFF): mean=%.2fms",
        len(lat_cached_ms),
        metrics["cache_on"]["mean_ms"],
        metrics["cache_on"]["median_ms"],
        metrics["cache_on"]["p95_ms"],
        metrics["cache_off"]["mean_ms"],
    )
    return metrics


if __name__ == "__main__":
    run_latency_benchmark()
