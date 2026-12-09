"""Domain and infrastructure feature extractor."""
from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

HOSTING_ASNS = {"AS14061", "AS24940", "AS16276", "AS51167", "AS49505", "AS9009", "AS20473"}
SUSPICIOUS_NS = {"ns1.fastflux-dns.biz", "ns2.offshore-host.xyz", "dns1.bulletproof-ns.top", "ns1.cheap-reg.club"}


class InfraFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract domain age, cert/ASN/NS risk flags, and shared-infrastructure counts."""

    def __init__(self) -> None:
        self.asn_counts_: dict[str, int] = {}
        self.ns_counts_: dict[str, int] = {}
        self.ip_counts_: dict[str, int] = {}

    def fit(self, X: pd.DataFrame, y=None):
        self.asn_counts_ = X.get("asn", pd.Series("", index=X.index)).fillna("").value_counts().to_dict()
        self.ns_counts_ = X.get("nameserver", pd.Series("", index=X.index)).fillna("").value_counts().to_dict()
        self.ip_counts_ = X.get("ip", pd.Series("", index=X.index)).fillna("").value_counts().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        age = pd.to_numeric(X.get("domain_age_days", pd.Series(365.0, index=X.index)), errors="coerce").fillna(365.0)
        asn = X.get("asn", pd.Series("", index=X.index)).fillna("").astype(str)
        ns = X.get("nameserver", pd.Series("", index=X.index)).fillna("").astype(str)
        ip = X.get("ip", pd.Series("", index=X.index)).fillna("").astype(str)
        cert = X.get("cert_issuer", pd.Series("", index=X.index)).fillna("").astype(str)

        return pd.DataFrame({
            "infra_domain_age_days": age,
            "infra_young_domain": (age < 90).astype(float),
            "infra_hosting_asn": asn.isin(HOSTING_ASNS).astype(float),
            "infra_suspicious_ns": ns.isin(SUSPICIOUS_NS).astype(float),
            "infra_free_cert": cert.isin(["Let's Encrypt", "ZeroSSL"]).astype(float),
            "infra_asn_shared_count": asn.map(self.asn_counts_).fillna(1).astype(float),
            "infra_ns_shared_count": ns.map(self.ns_counts_).fillna(1).astype(float),
            "infra_ip_shared_count": ip.map(self.ip_counts_).fillna(1).astype(float),
        }, index=X.index)
