# Architectural & Modeling Decisions (`docs/DECISIONS.md`)

## 1. Windows & CLI Execution
- **Decision:** Provide both `Makefile` and `scripts/run_stage.py` so every pipeline stage runs with one command on Linux/macOS (`make <stage>`) and Windows PowerShell (`python scripts/run_stage.py <stage>`).
- **Rationale:** GNU `make` is not installed by default on Windows.

## 2. Dataset Sampling & Subsets
- **Decision:** Cap large real datasets at `max_samples_per_dataset: 15000` (stratified) during unification so CPU-only training, SBERT embedding, and HDBSCAN clustering complete deterministically within minutes.
- **Rationale:** PhiUSIIL alone has ~235k rows; 15k stratified per source preserves class balance while keeping CPU runtime fast and reproducible.

## 3. Category Taxonomy Mapping
Every dataset is mapped into the 11-class taxonomy:
`phishing, brand_impersonation, fake_job_internship_scam, prize_reward_scam, financial_fraud, sms_spam_smishing, fake_social_account, social_bot, malware_distribution, other_cybercrime, benign`
- `phiusiil`: `label == 1` (or `0` depending on dataset encoding — verified during profiling!) -> `benign` vs `phishing`.
- `scam_spam`: `1` -> `sms_spam_smishing` (or `financial_fraud`/`prize_reward_scam` by keyword heuristic), `0` -> `benign`.
- `job_scams`: fraudulent -> `fake_job_internship_scam`, legitimate -> `benign`.
- `sms_spam`: `spam` -> `sms_spam_smishing`, `ham` -> `benign`.
- `insta_fake`: `fake` -> `fake_social_account`, `genuine` -> `benign`.
- `insta_bot` / `twibot22`: `bot` -> `social_bot`, `human` -> `benign`.
- `threat_intel`: mapped by indicator/category keywords (`phishing`, `malware_distribution`, `financial_fraud`, `other_cybercrime`).
- `benign_logo`: brand reference list + `benign` URL/webpage negatives.

## 4. Candidate Labeling & Synthetic Flagging
- All campaign clusters and anomaly detections are explicitly labeled **Candidate** (`candidate_campaign_id`, `anomalous — candidate for investigation`).
- Every synthetic or simulated field (timestamps, ASNs, nameservers, IPs, planted campaigns) is recorded in `is_synthetic_field` per record.
