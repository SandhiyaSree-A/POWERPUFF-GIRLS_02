"""Blocked / ANN vector similarity for campaign correlation."""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def find_similar_pairs(
    embeddings: np.ndarray,
    threshold: float = 0.78,
    max_neighbors: int = 25,
) -> list[tuple[int, int, float]]:
    """Find (i, j, cosine_sim) pairs above threshold using NearestNeighbors (avoids full O(n^2) materialization)."""
    if len(embeddings) < 2:
        return []
    k = min(max_neighbors + 1, len(embeddings))
    nn = NearestNeighbors(n_neighbors=k, metric="cosine", n_jobs=-1)
    nn.fit(embeddings)
    dists, indices = nn.kneighbors(embeddings)

    pairs: list[tuple[int, int, float]] = []
    seen: set[tuple[int, int]] = set()
    for i in range(len(embeddings)):
        for d, j in zip(dists[i], indices[i]):
            if i == j:
                continue
            sim = float(1.0 - d)
            if sim >= threshold:
                a, b = (i, int(j)) if i < int(j) else (int(j), i)
                if (a, b) not in seen:
                    seen.add((a, b))
                    pairs.append((a, b, sim))
    return pairs
