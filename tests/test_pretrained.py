"""Unit tests for pretrained model label mapping and caching."""
from __future__ import annotations

import numpy as np

from src.models.pretrained.base import PretrainedTextClassifier, map_logits_to_malicious_prob


def test_label_mapping_malicious_and_benign():
    probs = np.array([[0.90, 0.10], [0.15, 0.85]], dtype=np.float32)
    id2label = {0: "benign", 1: "phishing"}
    out = map_logits_to_malicious_prob(probs, id2label, ["phishing", "malicious"], ["benign", "legitimate"])
    assert np.allclose(out, [0.10, 0.85])


def test_label_mapping_reversed_indices():
    probs = np.array([[0.80, 0.20]], dtype=np.float32)
    id2label = {0: "spam", 1: "ham"}
    out = map_logits_to_malicious_prob(probs, id2label, ["spam"], ["ham"])
    assert np.allclose(out, [0.80])


def test_pretrained_cache_roundtrip(tmp_path):
    clf = PretrainedTextClassifier(
        name="dummy",
        repo_id="nonexistent/model",
        malicious_labels=["phishing"],
        benign_labels=["benign"],
        cache_dir=tmp_path,
    )
    arr = np.array([0.1, 0.9], dtype=np.float32)
    np.save(tmp_path / "dummy_testtag.npy", arr)
    loaded = clf.predict_proba(["a", "b"], cache_tag="testtag")
    assert loaded is not None
    assert np.allclose(loaded, arr)
