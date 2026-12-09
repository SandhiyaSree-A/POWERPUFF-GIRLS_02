"""URL lexical and brand-impersonation feature extractor."""
from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import tldextract
from rapidfuzz import fuzz
from sklearn.base import BaseEstimator, TransformerMixin

KNOWN_BRAND_DOMAINS = [
    "paypal.com", "microsoft.com", "amazon.com", "chase.com", "wellsfargo.com",
    "dhl.com", "fedex.com", "apple.com", "netflix.com", "binance.com",
    "irs.gov", "linkedin.com", "google.com", "facebook.com", "instagram.com",
]
KNOWN_BRAND_NAMES = [d.split(".")[0] for d in KNOWN_BRAND_DOMAINS]
SUSPICIOUS_KEYWORDS = [
    "login", "verify", "secure", "update", "bank", "wallet", "free", "claim",
    "signin", "account", "confirm", "suspend", "unlock", "bonus", "gift",
]
HIGH_RISK_TLDS = {"xyz", "top", "club", "info", "online", "site", "tk", "ml", "ga", "cf", "gq", "buzz", "work"}
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_single_url_features(url: str | None) -> dict[str, float]:
    if not url or not isinstance(url, str) or not url.strip():
        return {k: 0.0 for k in URL_FEATURE_NAMES}
    u = url.strip()
    parsed = urlparse(u if "://" in u else f"http://{u}")
    host = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""
    ext = tldextract.extract(u)
    reg_domain = f"{ext.domain}.{ext.suffix}".lower() if ext.domain and ext.suffix else host.lower()
    subdomains = [s for s in ext.subdomain.split(".") if s] if ext.subdomain else []

    u_lower = u.lower()
    sub_and_path = f"{ext.subdomain} {path} {query}".lower()
    misleading_brand = float(any(b in sub_and_path and b != ext.domain.lower() for b in KNOWN_BRAND_NAMES))
    max_brand_sim = max((fuzz.ratio(reg_domain, bd) / 100.0 for bd in KNOWN_BRAND_DOMAINS), default=0.0)
    if reg_domain in KNOWN_BRAND_DOMAINS:
        max_brand_sim = 1.0

    return {
        "url_length": float(len(u)),
        "url_dots": float(u.count(".")),
        "url_hyphens": float(u.count("-")),
        "url_digits": float(sum(c.isdigit() for c in u)),
        "url_special_chars": float(sum(not c.isalnum() for c in u)),
        "url_is_https": float(parsed.scheme.lower() == "https"),
        "url_num_subdomains": float(len(subdomains)),
        "url_path_length": float(len(path)),
        "url_query_length": float(len(query)),
        "url_ip_as_host": float(bool(IP_RE.match(host))),
        "url_suspicious_kw_count": float(sum(kw in u_lower for kw in SUSPICIOUS_KEYWORDS)),
        "url_entropy": _shannon_entropy(u),
        "url_misleading_brand": misleading_brand,
        "url_high_risk_tld": float(ext.suffix.lower() in HIGH_RISK_TLDS),
        "url_punycode": float("xn--" in host.lower()),
        "url_brand_fuzz_sim": float(max_brand_sim),
    }


URL_FEATURE_NAMES = [
    "url_length", "url_dots", "url_hyphens", "url_digits", "url_special_chars",
    "url_is_https", "url_num_subdomains", "url_path_length", "url_query_length",
    "url_ip_as_host", "url_suspicious_kw_count", "url_entropy",
    "url_misleading_brand", "url_high_risk_tld", "url_punycode", "url_brand_fuzz_sim",
]


class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer extracting lexical and brand-impersonation URL features."""

    def fit(self, X: pd.Series | pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.Series | pd.DataFrame) -> pd.DataFrame:
        urls = X["url"] if isinstance(X, pd.DataFrame) else X
        rows = [extract_single_url_features(u) for u in urls]
        return pd.DataFrame(rows, index=urls.index if hasattr(urls, "index") else None)
