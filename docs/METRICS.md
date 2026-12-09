# Evaluation Metrics & Honest Limitations (`docs/METRICS.md`)

## Efficiency Parameters Summary

| Expected Outcome | Metric | Measured Value | Dataset / Split | Caveats |
|---|---|---|---|---|
| Threat identification | Precision / Recall / F1 | P=0.9553, R=0.9580, F1=0.9566 | Unified held-out `test` | Fusion trained on `val`; includes synthetic campaigns |
| Threat classification | Coarse Accuracy / Macro-F1 | Acc=0.8948, F1=0.6474 | Text modalities `test` | Cross-dataset F1=0.4766 (domain shift) |
| Suspicious URL detection | TPR / FPR | TPR=1.0000, FPR=0.0015 | PhiUSIIL + synthetic URLs `test` | Calibrated for target FPR <= 1% |
| Campaign correlation | ARI / NMI / Pairwise F1 | ARI=0.0782, NMI=0.5204, F1=0.0086 | Planted campaigns + decoys | Evaluated on synthetic `campaign_id_truth` |
| Threat response | Avg detection latency | 171.70 ms (p95=398.02 ms) | 1,000 items (CPU, cache ON) | Cache OFF includes live SBERT encoding |
| Threat prioritisation | NDCG@20 / Spearman rho | NDCG@20=0.7352, rho=0.7524 | Unified dataset vs rubric | Reference severity is heuristic rubric |

## Honest Limitations & Ethical Considerations
1. **Synthetic enrichment**: Public datasets lack timestamps, infrastructure (ASN/NS/IP), and ground-truth campaign IDs; these are simulated and flagged in `is_synthetic_field`.
2. **Dataset shift**: Cross-dataset text F1 (0.4766) is lower than in-dataset F1 (0.6474), reflecting genuine domain shift between SMS/email spam and job/ad scams.
3. **Candidate attribution**: Campaign clusters and anomaly scores are **candidate** hypotheses for analyst triage, never proof of common ownership.
4. **Safety & ethics**: No live malicious URLs are ever contacted or scanned; all analysis uses static public datasets or synthetic data.
