"""Task 16: Consolidate all metrics into summary.json and docs/METRICS.md."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils.config import REPO_ROOT, load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger("src.eval.metrics")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def run_eval_consolidation() -> dict[str, Any]:
    cfg = load_config()
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    docs_dir = REPO_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    url_m = _load(metrics_dir / "url_clf.json")
    txt_m = _load(metrics_dir / "text_clf.json")
    soc_m = _load(metrics_dir / "social_clf.json")
    anom_m = _load(metrics_dir / "anomaly.json")
    fuse_m = _load(metrics_dir / "threat_identification.json")
    camp_m = _load(metrics_dir / "campaign_correlation.json")
    risk_m = _load(metrics_dir / "risk_ranking.json")
    lat_m = _load(metrics_dir / "latency.json")

    summary = {
        "threat_identification": fuse_m.get("overall_test", {}),
        "url_classifier": url_m.get("calibrated_test", {}),
        "text_classifier_coarse": txt_m.get("sbert_logreg_coarse", {}),
        "text_classifier_fine": txt_m.get("sbert_logreg_fine", {}),
        "text_cross_dataset": txt_m.get("cross_dataset_scam_to_jobs_and_ads", {}),
        "social_classifier": soc_m,
        "anomaly_detector": anom_m,
        "campaign_correlation": camp_m.get("ablation", {}).get("ensemble_multi_signal", {}),
        "risk_ranking": risk_m,
        "latency": lat_m,
    }
    (metrics_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    f_ov = summary["threat_identification"]
    u_ov = summary["url_classifier"]
    t_c = summary["text_classifier_coarse"]
    c_ov = summary["campaign_correlation"]
    r_ov = risk_m.get("risk_model", {})
    l_on = lat_m.get("cache_on", {})

    md = f"""# Evaluation Metrics & Honest Limitations (`docs/METRICS.md`)

## Efficiency Parameters Summary

| Expected Outcome | Metric | Measured Value | Dataset / Split | Caveats |
|---|---|---|---|---|
| Threat identification | Precision / Recall / F1 | P={f_ov.get('precision', 0):.4f}, R={f_ov.get('recall', 0):.4f}, F1={f_ov.get('f1', 0):.4f} | Unified held-out `test` | Fusion trained on `val`; includes synthetic campaigns |
| Threat classification | Coarse Accuracy / Macro-F1 | Acc={t_c.get('accuracy', 0):.4f}, F1={t_c.get('macro_f1', 0):.4f} | Text modalities `test` | Cross-dataset F1={summary['text_cross_dataset'].get('macro_f1', 0):.4f} (domain shift) |
| Suspicious URL detection | TPR / FPR | TPR={u_ov.get('recall_tpr', 0):.4f}, FPR={u_ov.get('fpr', 0):.4f} | PhiUSIIL + synthetic URLs `test` | Calibrated for target FPR <= 1% |
| Campaign correlation | ARI / NMI / Pairwise F1 | ARI={c_ov.get('ari', 0):.4f}, NMI={c_ov.get('nmi', 0):.4f}, F1={c_ov.get('pairwise_f1', 0):.4f} | Planted campaigns + decoys | Evaluated on synthetic `campaign_id_truth` |
| Threat response | Avg detection latency | {l_on.get('mean_ms', 0):.2f} ms (p95={l_on.get('p95_ms', 0):.2f} ms) | 1,000 items (CPU, cache ON) | Cache OFF includes live SBERT encoding |
| Threat prioritisation | NDCG@20 / Spearman rho | NDCG@20={r_ov.get('ndcg_at_20', 0):.4f}, rho={r_ov.get('spearman_rho', 0):.4f} | Unified dataset vs rubric | Reference severity is heuristic rubric |

## Honest Limitations & Ethical Considerations
1. **Synthetic enrichment**: Public datasets lack timestamps, infrastructure (ASN/NS/IP), and ground-truth campaign IDs; these are simulated and flagged in `is_synthetic_field`.
2. **Dataset shift**: Cross-dataset text F1 ({summary['text_cross_dataset'].get('macro_f1', 0):.4f}) is lower than in-dataset F1 ({t_c.get('macro_f1', 0):.4f}), reflecting genuine domain shift between SMS/email spam and job/ad scams.
3. **Candidate attribution**: Campaign clusters and anomaly scores are **candidate** hypotheses for analyst triage, never proof of common ownership.
4. **Safety & ethics**: No live malicious URLs are ever contacted or scanned; all analysis uses static public datasets or synthetic data.
"""
    (docs_dir / "METRICS.md").write_text(md, encoding="utf-8")
    logger.info("Consolidated metrics written to summary.json and docs/METRICS.md")
    return summary


if __name__ == "__main__":
    run_eval_consolidation()
