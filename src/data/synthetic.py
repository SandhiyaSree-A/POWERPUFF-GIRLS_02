"""Synthetic campaign, decoy, and temporal/infrastructure enrichment generator."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

BRANDS = [
    "PayPal", "Microsoft", "Amazon", "Chase", "WellsFargo",
    "DHL", "FedEx", "Apple", "Netflix", "Binance", "GovTax", "LinkedIn",
]

CATEGORIES = [
    "phishing",
    "brand_impersonation",
    "fake_job_internship_scam",
    "prize_reward_scam",
    "financial_fraud",
    "sms_spam_smishing",
    "fake_social_account",
    "social_bot",
    "malware_distribution",
    "other_cybercrime",
]

BENIGN_ASNS = ["AS15169", "AS13335", "AS16509", "AS8075", "AS32934", "AS20940"]
HOSTING_ASNS = ["AS14061", "AS24940", "AS16276", "AS51167", "AS49505", "AS9009", "AS20473"]

BENIGN_NS = ["ns1.cloudflare.com", "ns-101.awsdns-12.com", "ns1.google.com", "dns1.registrar-servers.com"]
SUSPICIOUS_NS = ["ns1.fastflux-dns.biz", "ns2.offshore-host.xyz", "dns1.bulletproof-ns.top", "ns1.cheap-reg.club", "ns1.namecheap-dns.org"]

REGISTRARS = ["Namecheap", "GoDaddy", "Porkbun", "Hostinger", "Alibaba Cloud", "Nicenic", "MarkMonitor"]
CERT_ISSUERS = ["Let's Encrypt", "ZeroSSL", "DigiCert", "Sectigo", "Google Trust Services"]

TEMPLATES = {
    "phishing": [
        "Urgent: Your {brand} account has been {action}. {cta} immediately at {url} to {outcome}.",
        "Security Alert from {brand}: Unusual sign-in detected. Please {cta} via {url} within 24 hours.",
        "{brand} Support: We noticed a {action} on your profile. {cta} here: {url}",
    ],
    "brand_impersonation": [
        "Official {brand} Portal: {cta} your billing details at {url} to avoid suspension.",
        "{brand} Customer Care: Your {brand} ID requires {action}. Visit {url} now.",
    ],
    "fake_job_internship_scam": [
        "Hiring Remote {brand} Intern! Earn $45/hr, no experience needed. {cta} at {url}",
        "Congratulations! You are shortlisted for {brand} Data Analyst role. {cta} onboarding fee at {url}",
    ],
    "prize_reward_scam": [
        "You won a $1000 {brand} Gift Card! {cta} your reward before it expires: {url}",
        "Exclusive {brand} Loyalty Bonus selected for you! {cta} now at {url}",
    ],
    "financial_fraud": [
        "Double your crypto with {brand} AI Trading Bot! Guaranteed 15% daily return. {cta}: {url}",
        "Instant {brand} loan approved! Zero credit check. {cta} at {url}",
    ],
    "sms_spam_smishing": [
        "[SMS] {brand}: Package delivery failed due to unpaid fee. {cta}: {url}",
        "[SMS] {brand} Bank: Card locked. {cta} identity at {url}",
    ],
}

SYNONYM_SWAPS = {
    "Urgent": ["Immediate", "Action Required", "Important", "Critical"],
    "immediately": ["right away", "promptly", "without delay", "ASAP"],
    "Verify": ["Confirm", "Validate", "Authenticate", "Re-verify"],
    "Update": ["Refresh", "Restore", "Renew", "Confirm"],
    "Claim": ["Redeem", "Collect", "Unlock", "Grab"],
    "suspended": ["restricted", "locked", "limited", "flagged"],
    "unusual": ["suspicious", "unauthorized", "unrecognized", "anomalous"],
}


def _paraphrase(text: str, rng: np.random.Generator) -> str:
    out = text
    for k, choices in SYNONYM_SWAPS.items():
        if k in out and rng.random() < 0.65:
            out = out.replace(k, str(rng.choice(choices)), 1)
    return out


def _sim_infra(is_malicious: bool, rng: np.random.Generator, shared_pool: dict[str, Any] | None = None) -> dict[str, Any]:
    if shared_pool is not None and rng.random() < 0.85:
        ip_prefix = shared_pool["ip_prefix"]
        ip = f"{ip_prefix}.{int(rng.integers(2, 250))}"
        asn = shared_pool["asn"]
        ns = shared_pool["nameserver"]
        reg = shared_pool["registrar"]
        cert = shared_pool["cert_issuer"]
        age = int(np.clip(rng.normal(25, 18), 1, 180))
    elif is_malicious:
        # Realistic overlap: 20% use major ASNs/CF, 80% hosting ASNs
        asn = str(rng.choice(BENIGN_ASNS if rng.random() < 0.20 else HOSTING_ASNS))
        ns = str(rng.choice(BENIGN_NS if rng.random() < 0.25 else SUSPICIOUS_NS))
        reg = str(rng.choice(REGISTRARS[:-1]))
        cert = str(rng.choice(CERT_ISSUERS[:2] if rng.random() < 0.8 else CERT_ISSUERS))
        ip = f"{int(rng.integers(45, 199))}.{int(rng.integers(10, 250))}.{int(rng.integers(1, 250))}.{int(rng.integers(2, 250))}"
        age = int(np.clip(rng.exponential(45), 1, 720))
    else:
        asn = str(rng.choice(BENIGN_ASNS if rng.random() < 0.85 else HOSTING_ASNS))
        ns = str(rng.choice(BENIGN_NS if rng.random() < 0.85 else SUSPICIOUS_NS))
        reg = str(rng.choice(REGISTRARS))
        cert = str(rng.choice(CERT_ISSUERS[2:] if rng.random() < 0.75 else CERT_ISSUERS))
        ip = f"{int(rng.integers(8, 220))}.{int(rng.integers(1, 250))}.{int(rng.integers(1, 250))}.{int(rng.integers(2, 250))}"
        age = int(np.clip(rng.normal(1400, 600), 30, 5000))

    return {
        "ip": ip,
        "asn": asn,
        "nameserver": ns,
        "registrar": reg,
        "domain_age_days": age,
        "cert_issuer": cert,
    }


def generate_synthetic_dataset(cfg: dict[str, Any]) -> pd.DataFrame:
    """Generate planted campaigns, hard-negative decoys, and lone suspicious/benign records."""
    seed = int(cfg["project"]["seed"])
    rng = np.random.default_rng(seed)
    scfg = cfg["data"]["synthetic"]
    start_dt = datetime.fromisoformat(scfg["reference_start_date"])
    window_days = int(scfg["window_days"])

    records: list[dict[str, Any]] = []
    rec_idx = 0

    def next_id() -> str:
        nonlocal rec_idx
        rec_idx += 1
        return f"syn_{rec_idx:06d}"

    # 1. Planted campaigns
    n_campaigns = int(scfg["n_planted_campaigns"])
    for c_i in range(1, n_campaigns + 1):
        camp_id = f"CAMP_{c_i:03d}"
        size = int(rng.integers(scfg["campaign_size_min"], scfg["campaign_size_max"] + 1))
        brand = str(rng.choice(BRANDS))
        cat = str(rng.choice(list(TEMPLATES.keys())))
        modality = "sms_spam_smishing" if cat == "sms_spam_smishing" else str(rng.choice(["url", "ad", "message", "social_post"]))
        if modality == "sms_spam_smishing":
            modality = "message"

        # Temporal profile: 35% emerging (late window), 35% decaying (early), 30% seasonal/mid
        profile = rng.choice(["emerging", "decaying", "seasonal"], p=[0.35, 0.35, 0.30])
        if profile == "emerging":
            c_start = int(rng.integers(window_days - 35, window_days - 7))
            burst_len = int(rng.integers(5, 25))
        elif profile == "decaying":
            c_start = int(rng.integers(0, 60))
            burst_len = int(rng.integers(10, 35))
        else:
            c_start = int(rng.integers(40, window_days - 40))
            burst_len = int(rng.integers(10, 30))

        shared_pool = {
            "ip_prefix": f"{int(rng.integers(45, 195))}.{int(rng.integers(10, 240))}.{int(rng.integers(1, 240))}",
            "asn": str(rng.choice(HOSTING_ASNS)),
            "nameserver": str(rng.choice(SUSPICIOUS_NS)),
            "registrar": str(rng.choice(REGISTRARS[:4])),
            "cert_issuer": str(rng.choice(CERT_ISSUERS[:2])),
        }
        shared_acct = f"@promo_{brand.lower()}_{c_i}" if rng.random() < 0.7 else None
        base_tmpl = str(rng.choice(TEMPLATES[cat]))
        tld = str(rng.choice(["xyz", "top", "club", "info", "online", "site"]))
        slug_prefix = f"{brand.lower()}-secure-{c_i}"

        for m_i in range(size):
            day_offset = int(np.clip(c_start + rng.integers(0, max(2, burst_len)), 0, window_days - 1))
            first_seen = start_dt + timedelta(days=day_offset, hours=int(rng.integers(0, 24)))
            last_seen = first_seen + timedelta(hours=int(rng.integers(1, 72)))
            obs_count = int(rng.integers(1, 15))
            domain = f"{slug_prefix}-{m_i % 5}.{tld}"
            url = f"https://{domain}/auth/login?id={c_i}{m_i}"
            action = str(rng.choice(["suspended", "locked", "flagged for review"]))
            cta = str(rng.choice(["Verify", "Update", "Claim"]))
            outcome = str(rng.choice(["restore access", "avoid suspension", "confirm identity"]))
            raw_text = _paraphrase(
                base_tmpl.format(brand=brand, action=action, cta=cta, outcome=outcome, url=url),
                rng,
            )
            infra = _sim_infra(True, rng, shared_pool=shared_pool)
            syn_fields = {k: True for k in ["raw_text", "url", "domain", "first_seen", "last_seen", "observation_count", "ip", "asn", "nameserver", "registrar", "domain_age_days", "cert_issuer", "campaign_id_truth"]}
            records.append({
                "record_id": next_id(),
                "source_dataset": "synthetic_campaign",
                "modality": modality,
                "raw_text": raw_text,
                "url": url,
                "domain": domain,
                "label_binary": "malicious",
                "label_category": cat,
                "brand_target": brand,
                "first_seen": first_seen.isoformat(),
                "last_seen": last_seen.isoformat(),
                "observation_count": obs_count,
                **infra,
                "redirect_target": f"https://cdn-{domain}/landing" if rng.random() < 0.3 else None,
                "shared_by_account": shared_acct,
                "campaign_id_truth": camp_id,
                "is_synthetic_field": json.dumps(syn_fields),
            })

    # 2. Decoy / hard-negative clusters (look similar, NOT a campaign -> campaign_id_truth = None)
    for d_i in range(int(scfg["n_decoy_clusters"])):
        brand = str(rng.choice(BRANDS))
        for m_i in range(int(scfg["decoy_size"])):
            day_offset = int(rng.integers(0, window_days))
            first_seen = start_dt + timedelta(days=day_offset)
            last_seen = first_seen + timedelta(hours=int(rng.integers(1, 24)))
            domain = f"news-{brand.lower()}-blog-{d_i}-{m_i}.com"
            url = f"https://{domain}/article/{m_i}"
            raw_text = f"Review of {brand} services and security features in 2026. Read more at {url}"
            infra = _sim_infra(False, rng)
            syn_fields = {k: True for k in ["raw_text", "url", "domain", "first_seen", "last_seen", "ip", "asn", "nameserver", "registrar", "domain_age_days", "cert_issuer"]}
            records.append({
                "record_id": next_id(),
                "source_dataset": "synthetic_decoy",
                "modality": "webpage",
                "raw_text": raw_text,
                "url": url,
                "domain": domain,
                "label_binary": "benign",
                "label_category": "benign",
                "brand_target": brand,
                "first_seen": first_seen.isoformat(),
                "last_seen": last_seen.isoformat(),
                "observation_count": int(rng.integers(1, 5)),
                **infra,
                "redirect_target": None,
                "shared_by_account": None,
                "campaign_id_truth": None,
                "is_synthetic_field": json.dumps(syn_fields),
            })

    # 3. Lone suspicious & lone benign items
    for is_mal, n_items, src_name in [
        (True, int(scfg["n_lone_suspicious"]), "synthetic_lone_malicious"),
        (False, int(scfg["n_lone_benign"]), "synthetic_lone_benign"),
    ]:
        for i in range(n_items):
            day_offset = int(rng.integers(0, window_days))
            first_seen = start_dt + timedelta(days=day_offset)
            last_seen = first_seen + timedelta(hours=int(rng.integers(1, 48)))
            brand = str(rng.choice(BRANDS)) if is_mal and rng.random() < 0.5 else None
            cat = str(rng.choice(list(TEMPLATES.keys()))) if is_mal else "benign"
            domain = f"lone-{'sec' if is_mal else 'info'}-{i}.{'xyz' if is_mal else 'com'}"
            url = f"https://{domain}/p/{i}"
            if is_mal:
                raw_text = f"Special notice: Verify your account details at {url} immediately."
            else:
                raw_text = f"Weekly newsletter update #{i}: community events and documentation at {url}."
            infra = _sim_infra(is_mal, rng)
            syn_fields = {k: True for k in ["raw_text", "url", "domain", "first_seen", "last_seen", "ip", "asn", "nameserver", "registrar", "domain_age_days", "cert_issuer"]}
            records.append({
                "record_id": next_id(),
                "source_dataset": src_name,
                "modality": str(rng.choice(["url", "message", "ad"])),
                "raw_text": raw_text,
                "url": url,
                "domain": domain,
                "label_binary": "malicious" if is_mal else "benign",
                "label_category": cat,
                "brand_target": brand,
                "first_seen": first_seen.isoformat(),
                "last_seen": last_seen.isoformat(),
                "observation_count": int(rng.integers(1, 6)),
                **infra,
                "redirect_target": None,
                "shared_by_account": None,
                "campaign_id_truth": None,
                "is_synthetic_field": json.dumps(syn_fields),
            })

    return pd.DataFrame(records)


def enrich_real_records(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Add clearly-flagged synthetic timestamps and infrastructure fields to real records."""
    rng = np.random.default_rng(int(cfg["project"]["seed"]) + 101)
    start_dt = datetime.fromisoformat(cfg["data"]["synthetic"]["reference_start_date"])
    window_days = int(cfg["data"]["synthetic"]["window_days"])

    n = len(df)
    day_offsets = rng.integers(0, window_days, size=n)
    first_seen = [(start_dt + timedelta(days=int(d), hours=int(rng.integers(0, 24)))).isoformat() for d in day_offsets]
    last_seen = [(datetime.fromisoformat(fs) + timedelta(hours=int(rng.integers(1, 72)))).isoformat() for fs in first_seen]
    obs_counts = rng.integers(1, 10, size=n)

    is_mal_arr = (df["label_binary"] == "malicious").to_numpy()
    infra_rows = [_sim_infra(bool(m), rng) for m in is_mal_arr]
    infra_df = pd.DataFrame(infra_rows, index=df.index)

    out = df.copy()
    out["first_seen"] = first_seen
    out["last_seen"] = last_seen
    out["observation_count"] = obs_counts
    for col in ["ip", "asn", "nameserver", "registrar", "domain_age_days", "cert_issuer"]:
        out[col] = infra_df[col]
    out["redirect_target"] = None
    out["shared_by_account"] = None
    out["campaign_id_truth"] = None
    syn_dict = {
        "first_seen": True,
        "last_seen": True,
        "observation_count": True,
        "ip": True,
        "asn": True,
        "nameserver": True,
        "registrar": True,
        "domain_age_days": True,
        "cert_issuer": True,
    }
    out["is_synthetic_field"] = json.dumps(syn_dict)
    return out
