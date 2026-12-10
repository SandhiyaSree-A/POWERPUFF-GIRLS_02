"""Base wrapper for Hugging Face pretrained classifiers with batching, label mapping, and disk caching."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.config import REPO_ROOT
from src.utils.logging_utils import get_logger

logger = get_logger("src.models.pretrained.base")


def map_logits_to_malicious_prob(
    probs: np.ndarray,
    id2label: dict[int, str],
    malicious_labels: list[str],
    benign_labels: list[str],
) -> np.ndarray:
    """Map model class probabilities to P(malicious) in [0, 1]."""
    mal_set = {lbl.lower() for lbl in malicious_labels}
    ben_set = {lbl.lower() for lbl in benign_labels}
    mal_indices = [idx for idx, lbl in id2label.items() if str(lbl).lower() in mal_set]
    if mal_indices:
        return np.clip(probs[:, mal_indices].sum(axis=1), 0.0, 1.0)
    ben_indices = [idx for idx, lbl in id2label.items() if str(lbl).lower() in ben_set]
    if ben_indices:
        return np.clip(1.0 - probs[:, ben_indices].sum(axis=1), 0.0, 1.0)
    # Fallback: assume index 1 is positive if binary
    if probs.shape[1] >= 2:
        return np.clip(probs[:, 1], 0.0, 1.0)
    return np.zeros(len(probs), dtype=np.float32)


class PretrainedTextClassifier:
    """CPU-only Hugging Face sequence classifier wrapper with disk caching."""

    def __init__(
        self,
        name: str,
        repo_id: str,
        malicious_labels: list[str],
        benign_labels: list[str],
        max_length: int = 128,
        batch_size: int = 64,
        cache_dir: Path | None = None,
    ) -> None:
        self.name = name
        self.repo_id = repo_id
        self.malicious_labels = malicious_labels
        self.benign_labels = benign_labels
        self.max_length = max_length
        self.batch_size = batch_size
        self.cache_dir = cache_dir or (REPO_ROOT / "artifacts" / "pretrained_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._tokenizer = None
        self._model = None
        self._id2label: dict[int, str] = {}

    def _load(self) -> bool:
        if self._model is not None:
            return True
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.repo_id, local_files_only=True)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.repo_id, local_files_only=True, low_cpu_mem_usage=False
            )
            self._model.eval()
            self._model.to("cpu")
            raw_map = getattr(self._model.config, "id2label", {0: "LABEL_0", 1: "LABEL_1"})
            self._id2label = {int(k): str(v) for k, v in raw_map.items()}
            return True
        except Exception as exc:
            logger.warning("Pretrained model %s (%s) unavailable locally: %s", self.name, self.repo_id, exc)
            return False

    def _cache_key(self, inputs: list[str]) -> str:
        h = hashlib.sha256()
        h.update(self.repo_id.encode("utf-8"))
        for s in inputs[:50]:
            h.update(str(s).encode("utf-8", errors="ignore"))
        h.update(str(len(inputs)).encode("utf-8"))
        return h.hexdigest()[:16]

    def predict_proba(self, inputs: list[str], cache_tag: str | None = None) -> np.ndarray | None:
        """Return P(malicious) array of shape (N,) or None if model unavailable."""
        if not inputs:
            return np.array([], dtype=np.float32)
        tag = cache_tag or self._cache_key(inputs)
        cache_file = self.cache_dir / f"{self.name}_{tag}.npy"
        if cache_file.exists():
            arr = np.load(cache_file)
            if len(arr) == len(inputs):
                return arr

        if not self._load():
            return None

        import torch

        all_probs: list[np.ndarray] = []
        clean = [s if isinstance(s, str) and s.strip() else "empty" for s in inputs]
        with torch.no_grad():
            for i in range(0, len(clean), self.batch_size):
                batch = clean[i : i + self.batch_size]
                enc = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                logits = self._model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                all_probs.append(probs)

        full_probs = np.vstack(all_probs)
        mal_probs = map_logits_to_malicious_prob(
            full_probs, self._id2label, self.malicious_labels, self.benign_labels
        ).astype(np.float32)
        np.save(cache_file, mal_probs)
        return mal_probs
