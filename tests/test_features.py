"""Unit tests for feature extractors."""
from __future__ import annotations

import pandas as pd

from src.features.infra_features import InfraFeatureExtractor
from src.features.social_features import SocialFeatureExtractor
from src.features.temporal_features import TemporalFeatureExtractor
from src.features.text_features import TextFeatureExtractor
from src.features.url_features import URLFeatureExtractor


def test_url_features():
    df = pd.DataFrame({"url": ["https://paypal.com.login-verify.xyz/auth?id=1", "https://www.google.com", None]})
    out = URLFeatureExtractor().fit_transform(df)
    assert len(out) == 3
    assert out.loc[0, "url_misleading_brand"] == 1.0
    assert out.loc[0, "url_high_risk_tld"] == 1.0
    assert out.loc[1, "url_brand_fuzz_sim"] == 1.0
    assert out.loc[2, "url_length"] == 0.0


def test_text_features():
    df = pd.DataFrame({"raw_text": ["URGENT! Verify your bank password NOW at https://x.xyz!", "Hello world"]})
    out = TextFeatureExtractor().fit_transform(df)
    assert out.loc[0, "txt_urgency_count"] >= 1.0
    assert out.loc[0, "txt_credential_count"] >= 1.0
    assert out.loc[0, "txt_url_count"] == 1.0
    assert out.loc[1, "txt_url_count"] == 0.0


def test_infra_and_temporal_features():
    df = pd.DataFrame({
        "domain_age_days": [10, 1000],
        "asn": ["AS14061", "AS15169"],
        "nameserver": ["ns1.fastflux-dns.biz", "ns1.google.com"],
        "ip": ["1.2.3.4", "8.8.8.8"],
        "cert_issuer": ["Let's Encrypt", "DigiCert"],
        "first_seen": ["2026-06-01T00:00:00", "2026-06-02T00:00:00"],
        "last_seen": ["2026-06-01T02:00:00", "2026-06-02T12:00:00"],
        "observation_count": [10, 2],
        "redirect_target": ["https://a.xyz", None],
    })
    infra = InfraFeatureExtractor().fit_transform(df)
    assert infra.loc[0, "infra_young_domain"] == 1.0
    assert infra.loc[1, "infra_young_domain"] == 0.0
    temp = TemporalFeatureExtractor().fit_transform(df)
    assert temp.loc[0, "temp_burst_rate"] == 5.0
    assert temp.loc[0, "temp_has_redirect"] == 1.0


def test_social_features():
    df = pd.DataFrame({
        "profile pic": [0], "nums/length username": [0.5], "fullname words": [1],
        "nums/length fullname": [0.0], "name==username": [1], "description length": [0],
        "external URL": [0], "private": [0], "#posts": [0], "#followers": [10], "#follows": [500],
    })
    soc = SocialFeatureExtractor().fit_transform(df)
    assert soc.loc[0, "soc_follower_following_ratio"] == 10.0 / 500.0
