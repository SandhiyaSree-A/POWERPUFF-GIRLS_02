"""HDBSCAN and Louvain community detection for candidate campaign discovery."""
from __future__ import annotations

import community as community_louvain
import hdbscan
import networkx as nx
import numpy as np


def run_hdbscan_clustering(
    fused_features: np.ndarray,
    min_cluster_size: int = 5,
    min_samples: int = 3,
) -> np.ndarray:
    """Run HDBSCAN on fused embeddings; returns cluster labels (-1 = noise)."""
    if len(fused_features) < min_cluster_size:
        return np.full(len(fused_features), -1, dtype=int)
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
    )
    return clusterer.fit_predict(fused_features)


def run_louvain_communities(G: nx.Graph, record_ids: list[str], seed: int = 42) -> np.ndarray:
    """Run Louvain community detection on the entity graph and map back to record_ids."""
    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        return np.full(len(record_ids), -1, dtype=int)
    partition = community_louvain.best_partition(G, random_state=seed)
    return np.array([partition.get(rid, -1) for rid in record_ids], dtype=int)
