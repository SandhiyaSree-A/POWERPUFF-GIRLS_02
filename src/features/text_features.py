"""Text lexical feature extractor and cached multilingual SBERT embedder."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

URGENCY_WORDS = {"urgent", "immediately", "asap", "expire", "expires", "limited", "suspended", "locked", "action required", "24 hours"}
FINANCIAL_WORDS = {"bank", "crypto", "wallet", "bitcoin", "loan", "credit", "payment", "invoice", "fee", "transfer", "profit", "guaranteed"}
REWARD_WORDS = {"won", "winner", "prize", "gift", "bonus", "reward", "claim", "free", "congratulations", "selected"}
CREDENTIAL_WORDS = {"password", "login", "verify", "confirm", "authenticate", "ssn", "pin", "otp", "account"}
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
PHONE_RE = re.compile(r"\+?\d[\d\-\s]{7,}\d")


def extract_single_text_features(text: str | None) -> dict[str, float]:
    if not text or not isinstance(text, str):
        return {k: 0.0 for k in TEXT_FEATURE_NAMES}
    t_lower = text.lower()
    n_chars = max(1, len(text))
    n_upper = sum(1 for c in text if c.isupper())
    return {
        "txt_length": float(len(text)),
        "txt_urgency_count": float(sum(w in t_lower for w in URGENCY_WORDS)),
        "txt_financial_count": float(sum(w in t_lower for w in FINANCIAL_WORDS)),
        "txt_reward_count": float(sum(w in t_lower for w in REWARD_WORDS)),
        "txt_credential_count": float(sum(w in t_lower for w in CREDENTIAL_WORDS)),
        "txt_exclamations": float(text.count("!")),
        "txt_caps_ratio": float(n_upper / n_chars),
        "txt_url_count": float(len(URL_RE.findall(text))),
        "txt_phone_count": float(len(PHONE_RE.findall(text))),
        "txt_is_ascii": float(text.isascii()),
    }


TEXT_FEATURE_NAMES = [
    "txt_length", "txt_urgency_count", "txt_financial_count", "txt_reward_count",
    "txt_credential_count", "txt_exclamations", "txt_caps_ratio",
    "txt_url_count", "txt_phone_count", "txt_is_ascii",
]


class TextFeatureExtractor(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer for handcrafted text risk features."""

    def fit(self, X: pd.Series | pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.Series | pd.DataFrame) -> pd.DataFrame:
        texts = X["raw_text"] if isinstance(X, pd.DataFrame) else X
        rows = [extract_single_text_features(t) for t in texts]
        return pd.DataFrame(rows, index=texts.index if hasattr(texts, "index") else None)


def compute_or_load_sbert_embeddings(
    texts: list[str],
    model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
    cache_path: Path | None = None,
    batch_size: int = 128,
) -> np.ndarray:
    """Compute or load cached SBERT embeddings."""
    if cache_path is not None and cache_path.exists():
        arr = np.load(cache_path)
        if len(arr) == len(texts):
            return arr

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    clean_texts = [t if isinstance(t, str) and t.strip() else "empty" for t in texts]
    emb = model.encode(clean_texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True)
    emb = np.asarray(emb, dtype=np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, emb)
    return emb
