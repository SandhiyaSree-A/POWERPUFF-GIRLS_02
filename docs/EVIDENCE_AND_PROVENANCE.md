# Evidence & Provenance Guide (`docs/EVIDENCE_AND_PROVENANCE.md`)

## 1. Evidence Behind Risk Scoring (`0–100`)
Every threat's `risk_score` is computed by a transparent, auditable weighted formula in [src/risk/scoring.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/risk/scoring.py) (weights in [configs/config.yaml](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/configs/config.yaml)):

| Factor | Weight | Source / Signal |
|---|---:|---|
| `model_confidence` | 0.25 | Fusion `threat_score` from Models 1–4 |
| `category_impact` | 0.20 | Severity map (e.g., `financial_fraud=1.0`, `phishing=0.95`) |
| `brand_criticality` | 0.15 | Critical brand list (PayPal, Chase, GovTax, Microsoft, etc.) |
| `campaign_size_growth` | 0.15 | Log-scaled member count of `candidate_campaign_id` |
| `infra_reuse` | 0.10 | Log-scaled shared ASN count |
| `recency` | 0.08 | Exponential decay from `first_seen` |
| `victim_reach` | 0.07 | Log-scaled `observation_count` |

Every record stores a `factor_breakdown` JSON showing the exact point contribution of each factor, and ranking accuracy is measured in [src/risk/ranking_eval.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/risk/ranking_eval.py) (`NDCG@20 = 0.7352`, `Spearman rho = 0.7524`).

---

## 2. Evidence Behind Candidate Campaigns
A cluster in `artifacts/graphs/campaigns.json` is only promoted to a **Candidate Campaign** (`CAND_CAMP_*`) when **$\ge 2$ independent signals** agree:
- `hdbscan_fused_cluster` (SBERT + infra + temporal density)
- `content_similarity` (SBERT cosine $\ge 0.78$)
- `shared_infra_asn` / `shared_infra_ns`
- `shared_brand_target`
- `graph_louvain_community`

Every campaign record and HTML report (`artifacts/reports/campaign_*.html`) includes `signals_fired`, `shared_asns`, `shared_nameservers`, and `evidence_snippets` with exact `record_id` and `source_dataset` provenance.
