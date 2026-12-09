"""Task 13b: Jinja2 HTML CTI campaign reports, weekly summary, and IOC CSV."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
from jinja2 import Template

from src.utils.config import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger("src.cti.report")

CAMPAIGN_TEMPLATE = Template("""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>CTI Report: {{ camp.candidate_campaign_id }}</title>
<style>body{font-family:Arial,sans-serif;max-width:960px;margin:24px auto;line-height:1.5;color:#222}
.badge{display:inline-block;padding:4px 10px;border-radius:4px;background:#b91c1c;color:#fff;font-weight:bold}
.caveat{background:#fef3c7;border-left:4px solid #d97706;padding:10px;margin:12px 0}
table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border:1px solid #ddd;padding:8px;text-align:left}th{background:#f3f4f6}</style>
</head>
<body>
<h1>Candidate Campaign Report: {{ camp.candidate_campaign_id }}</h1>
<p><span class="badge">Risk Tier: {{ risk_tier }}</span> | <strong>Status:</strong> Candidate (Unconfirmed Attribution) | <strong>Size:</strong> {{ camp.size }} items</p>
<div class="caveat"><strong>Caveat:</strong> Similarity, clustering, and anomaly scores are hypotheses to investigate, not proof of common ownership or confirmed attribution.</div>
<h2>Executive Summary</h2>
<p>Window: {{ camp.first_seen }} to {{ camp.last_seen }}. Triggered by signals: <code>{{ camp.signals_fired | join(', ') }}</code>. Mean threat score: {{ "%.3f"|format(camp.mean_threat_score) }}.</p>
<h2>Targets &amp; Infrastructure</h2>
<ul>
  <li><strong>Brand Targets:</strong> {{ camp.brand_targets }}</li>
  <li><strong>Categories:</strong> {{ camp.category_distribution }}</li>
  <li><strong>Shared ASNs:</strong> {{ camp.shared_asns }}</li>
  <li><strong>Shared Nameservers:</strong> {{ camp.shared_nameservers }}</li>
</ul>
<h2>Evidence Snippets (with Source References)</h2>
<table><tr><th>Record ID</th><th>Source Dataset</th><th>Snippet</th></tr>
{% for ev in camp.evidence_snippets %}
<tr><td>{{ ev.record_id }}</td><td>{{ ev.source_dataset }}</td><td>{{ ev.snippet }}</td></tr>
{% endfor %}
</table>
<h2>Recommended Actions</h2>
<ul>
  <li>Review and block high-confidence IOCs (domains/URLs) in DNS/proxy blocklists.</li>
  <li>Notify targeted brand security teams for takedown assessment.</li>
  <li>Issue user advisory for observed lure patterns.</li>
</ul>
</body></html>""")

WEEKLY_TEMPLATE = Template("""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Weekly CTI Summary</title>
<style>body{font-family:Arial,sans-serif;max-width:960px;margin:24px auto;line-height:1.5;color:#222}
table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border:1px solid #ddd;padding:8px;text-align:left}th{background:#f3f4f6}</style>
</head>
<body>
<h1>Weekly Cyber Threat Intelligence Summary</h1>
<p><strong>Total Records Analysed:</strong> {{ total_records }} | <strong>Flagged Threats:</strong> {{ total_threats }} | <strong>Candidate Campaigns:</strong> {{ n_campaigns }}</p>
<h2>Top Candidate Campaigns by Risk</h2>
<table><tr><th>Candidate Campaign</th><th>Size</th><th>Max Risk</th><th>Tier</th><th>Top Category</th></tr>
{% for c in top_campaigns %}
<tr><td>{{ c.candidate_campaign_id }}</td><td>{{ c.member_count }}</td><td>{{ "%.1f"|format(c.max_risk_score) }}</td><td>{{ c.risk_tier }}</td><td>{{ c.top_category }}</td></tr>
{% endfor %}
</table>
<h2>Emerging Threat Signals</h2>
<p>New candidate campaigns in current window: {{ emerging.n_new_candidate_campaigns }} | Top burst terms: {{ emerging.top_burst_terms[:8] | map(attribute='term') | join(', ') }}</p>
</body></html>""")


def generate_reports(n_campaigns: int = 6) -> dict[str, Any]:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    graphs_dir = resolve_path(cfg["paths"]["graphs_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(proc_dir / "unified.parquet")
    preds = pd.read_parquet(proc_dir / "predictions.parquet")
    campaigns = json.loads((graphs_dir / "campaigns.json").read_text(encoding="utf-8"))
    ranked_camps = pd.read_csv(reports_dir / "risk_ranked_campaigns.csv")
    emerging = json.loads((metrics_dir / "emerging.json").read_text(encoding="utf-8"))

    tier_map = dict(zip(ranked_camps["candidate_campaign_id"], ranked_camps["risk_tier"]))
    camp_map = {c["candidate_campaign_id"]: c for c in campaigns}

    generated_files = []
    for cid in ranked_camps["candidate_campaign_id"].head(n_campaigns):
        if cid not in camp_map:
            continue
        html = CAMPAIGN_TEMPLATE.render(camp=camp_map[cid], risk_tier=tier_map.get(cid, "Medium"))
        out_file = reports_dir / f"campaign_{cid}.html"
        out_file.write_text(html, encoding="utf-8")
        generated_files.append(str(out_file.name))

    weekly_html = WEEKLY_TEMPLATE.render(
        total_records=len(df),
        total_threats=int(preds["is_threat"].sum()),
        n_campaigns=len(campaigns),
        top_campaigns=ranked_camps.head(10).to_dict(orient="records"),
        emerging=emerging,
    )
    (reports_dir / "weekly_summary.html").write_text(weekly_html, encoding="utf-8")

    # Export IOC CSV
    iocs = df.merge(preds[["record_id", "is_threat", "threat_score"]], on="record_id")
    iocs = iocs[(iocs["is_threat"] == 1) & (iocs["url"].notna() | iocs["domain"].notna())][
        ["record_id", "source_dataset", "url", "domain", "ip", "asn", "label_category", "threat_score"]
    ].head(1000)
    iocs.to_csv(reports_dir / "iocs.csv", index=False)
    logger.info("Generated %d campaign HTML reports, weekly_summary.html, and iocs.csv", len(generated_files))
    return {"campaign_reports": generated_files, "weekly_summary": "weekly_summary.html", "iocs_csv": "iocs.csv"}


if __name__ == "__main__":
    generate_reports()
