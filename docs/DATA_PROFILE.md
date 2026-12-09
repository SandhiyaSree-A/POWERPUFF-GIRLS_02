# Dataset Profile (`docs/DATA_PROFILE.md`)

Generated during Task 1 inspection of `data/raw/`.

| Dataset | Status | Rows | Cols | Label Distribution | Missing Values | Timestamps Present |
|---|---|---:|---:|---|---|---|
| `phiusiil` | OK | 235,795 | 55 | `label`: 1 (legitimate) / 0 (phishing) | None (0) | No |
| `scam_spam` | OK | 42,619 | 3 | `is_spam`: 0 (25,187), 1 (17,432) | None (0) | No |
| `job_scams` | OK | 900 | 13 | `label`: fraudulent (300), suspicious (300), legitimate (300) | `location`: 14 | No |
| `insta_bot` | OK | 5,000 | 13 | `fake`: 0 (2,500), 1 (2,500) | None (0) | No |
| `threat_intel` | OK | Repo | - | Reference taxonomy / README | - | No |
| `twibot22` | OK (repo) | Repo | - | Code/metadata only (full graph external) | - | No |
| `benign_logo` | Unavailable | 0 | - | - | - | - |
| `insta_fake` | Manual | 0 | - | - | - | - |
| `sms_spam` | Manual | 0 | - | - | - | - |

## Key Observations
1. **No timestamps** are present in any of the downloaded tabular datasets -> justifies the clearly-labeled synthetic temporal enrichment layer in Task 2.
2. **No campaign IDs** are present in any public dataset -> justifies planted campaigns + hard-negative decoys in Task 2.
3. **PhiUSIIL** has 54 pre-extracted features; to prevent leakage and ensure realistic URL-only + infra evaluation, we separate raw URL string features from PhiUSIIL's page/HTML features.
