"""Task 13a: STIX 2.1 bundle export for candidate campaigns and IOCs."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
from stix2 import AttackPattern, Bundle, Campaign, Identity, Indicator, Relationship, Report

from src.utils.config import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger("src.cti.stix_export")


def export_stix_bundle(max_campaigns: int = 10) -> dict[str, Any]:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    graphs_dir = resolve_path(cfg["paths"]["graphs_dir"])
    stix_dir = resolve_path(cfg["paths"]["stix_dir"])
    stix_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(proc_dir / "unified.parquet")
    campaigns = json.loads((graphs_dir / "campaigns.json").read_text(encoding="utf-8"))
    campaigns_sorted = sorted(campaigns, key=lambda c: c.get("mean_threat_score", 0.0) * c.get("size", 1), reverse=True)[:max_campaigns]

    objects: list[Any] = []
    ap_phish = AttackPattern(
        name="Phishing: Spearphishing Link",
        description="MITRE ATT&CK T1566.002 — Adversaries send links to malicious/phishing infrastructure.",
        external_references=[{"source_name": "mitre-attack", "external_id": "T1566.002"}],
    )
    objects.append(ap_phish)

    brand_identities: dict[str, Identity] = {}
    rec_lookup = df.set_index("record_id")

    for camp in campaigns_sorted:
        cid = camp["candidate_campaign_id"]
        c_obj = Campaign(
            name=f"Candidate {cid}",
            description=(
                f"Candidate cybercrime campaign (size={camp['size']}, signals={camp['signals_fired']}). "
                "NOTE: Candidate correlation hypothesis, not confirmed attribution."
            ),
        )
        objects.append(c_obj)
        obj_refs = [c_obj.id, ap_phish.id]

        for brand in list(camp.get("brand_targets", {}).keys())[:3]:
            if brand not in brand_identities:
                ident = Identity(name=str(brand), identity_class="organization")
                brand_identities[brand] = ident
                objects.append(ident)
            rel_t = Relationship(relationship_type="targets", source_ref=c_obj.id, target_ref=brand_identities[brand].id)
            objects.extend([rel_t])
            obj_refs.append(rel_t.id)

        for rid in camp.get("member_record_ids", [])[:5]:
            if rid not in rec_lookup.index:
                continue
            row = rec_lookup.loc[rid]
            url_val = row.get("url")
            dom_val = row.get("domain")
            if pd.notna(url_val) and str(url_val).strip():
                safe_u = str(url_val).replace("'", "")
                pattern = f"[url:value = '{safe_u}']"
            elif pd.notna(dom_val) and str(dom_val).strip():
                safe_d = str(dom_val).replace("'", "")
                pattern = f"[domain-name:value = '{safe_d}']"
            else:
                continue
            ind = Indicator(
                name=f"IOC from {cid} ({rid})",
                pattern=pattern,
                pattern_type="stix",
                description=f"Source: {row.get('source_dataset')} | record_id={rid}",
            )
            rel_i = Relationship(relationship_type="indicates", source_ref=ind.id, target_ref=c_obj.id)
            objects.extend([ind, rel_i])
            obj_refs.extend([ind.id, rel_i.id])

        rep = Report(
            name=f"CTI Candidate Report: {cid}",
            published="2026-12-01T00:00:00Z",
            object_refs=obj_refs,
            description=f"Automated candidate campaign report for {cid}.",
        )
        objects.append(rep)

    bundle = Bundle(objects=objects)
    out_path = stix_dir / "bundle.json"
    out_path.write_text(bundle.serialize(pretty=True), encoding="utf-8")
    logger.info("Exported STIX 2.1 bundle with %d objects to %s", len(objects), out_path)
    return {"n_objects": len(objects), "bundle_path": str(out_path)}


if __name__ == "__main__":
    export_stix_bundle()
