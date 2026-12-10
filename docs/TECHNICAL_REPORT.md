# Technical Report: AI-Powered Cyber Threat Intelligence & Campaign Discovery System

## 1. Executive Summary
This system is an **intelligent digital patrolling and cyber threat intelligence (CTI)** platform. Unlike conventional detectors that only ask *"is this single URL malicious?"*, it asks **"is this item part of a larger cybercrime campaign, and what else is connected to it?"**

All campaign clusters and anomaly detections are explicitly labeled **Candidate** hypotheses for analyst investigation, and all synthetic/simulated enrichments are flagged in `is_synthetic_field`.

---

## 2. Technology Stack

| Layer | Technologies Used | Purpose |
|---|---|---|
| **Language & Runtime** | Python 3.12 | Core pipeline, ML training, and web serving |
| **Data & Storage** | `pandas`, `numpy`, `pyarrow` (Parquet) | Unified schema, feature tables, and fast columnar I/O |
| **Feature Engineering** | `tldextract`, `rapidfuzz`, `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`), `scikit-learn` | URL lexical parsing, fuzzy brand matching, 384-dim multilingual embeddings |
| **Supervised ML** | `scikit-learn` (LogReg, Random Forest, LinearSVC, IsolationForest), `xgboost`, `imbalanced-learn` | Threat classification, calibration, and anomaly detection |
| **Campaign Correlation** | `scikit-learn` (`NearestNeighbors`), `hdbscan`, `networkx`, `python-louvain`, `pyvis` | Blocked cosine similarity, density clustering, graph community detection, interactive visualization |
| **CTI & Reporting** | `stix2`, `jinja2`, `markdown` | STIX 2.1 bundle export and HTML/CSV intelligence reports |
| **Web Dashboard & Media** | `streamlit`, `plotly`, `opencv-python-headless` | Interactive 7-page ThreatMesh dashboard, live scoring, QR code decoding from images/videos |
| **Testing & Reproducibility** | `pytest`, `pyyaml`, `joblib`, `Makefile` / `scripts/run_stage.py` | Unit/leakage/STIX tests, pinned seed (`42`), one-command stage execution |

---

## 3. Feature Engineering Methods (`src/features/`)

1. **URL Features (`url_features.py`)**:
   - Extracts 16 lexical & brand-impersonation features: URL length, dot/hyphen/digit/special-char counts, HTTPS flag, subdomain count, path/query lengths, IP-as-host regex, Shannon entropy, punycode (`xn--`), high-risk TLD flag, suspicious keyword count (`login`, `verify`, `bank`, etc.), misleading brand in subdomain/path, and `rapidfuzz` similarity against known brand domains.
2. **Text Features (`text_features.py`)**:
   - Handcrafted risk indicators: urgency, financial, reward, and credential-request word counts; exclamation/ALL-CAPS ratios; URL & phone counts.
   - **Multilingual SBERT Embeddings**: 384-dimensional normalized vectors from `paraphrase-multilingual-MiniLM-L12-v2` (cached to `artifacts/embeddings/sbert_unified.npy`).
3. **Infrastructure Features (`infra_features.py`)**:
   - Domain age, young-domain flag (`< 90` days), hosting ASN flag, suspicious nameserver flag, free cert issuer flag, and shared-infrastructure counts (how many records share the same ASN, NS, or IP).
4. **Temporal Features (`temporal_features.py`)**:
   - Observation count, duration hours, burst rate (`obs / duration_hours`), day of week, hour of day, and redirect flag.
5. **Social Account Features (`social_features.py`)**:
   - Profile picture flag, username/fullname digit ratios, bio length, external URL flag, private flag, post/follower/following counts, and follower-to-following ratio.

---

## 4. Algorithms, Implementation & Measured Results

### 4.1 Anti-Leakage Data Splitting (`src/data/split.py`)
- **Algorithm**: `StratifiedGroupKFold` (7 folds -> ~70% train / 15% val / 15% test) grouped by `campaign_id_truth` and `domain` so no domain or campaign leaks across splits.
- **Temporal Split**: 75th-percentile `first_seen` cutoff (`historical` vs `current`) for emerging-trend evaluation.

### 4.2 Model 1: URL Classifier (`src/models/url_clf.py`)
- **Algorithms**: Logistic Regression (baseline), Random Forest (`n_estimators=200`, `class_weight="balanced"`), and XGBoost (`scale_pos_weight`).
- **Calibration & Thresholding**: Best model (Random Forest) calibrated with Isotonic Regression (`CalibratedClassifierCV`) on `val`; decision threshold tuned for `FPR <= 1%`.
- **Result**: `ROC-AUC = 0.9996`, `TPR = 1.0000`, `FPR = 0.0015`.

### 4.3 Model 2: Text Classifier (`src/models/text_clf.py`)
- **Algorithms**: TF-IDF (`ngram_range=(1,2)`) + `LinearSVC` (baseline) vs **SBERT + Logistic Regression** for both 4-class coarse (`normal`, `scam`, `phishing`, `impersonation`) and fine cybercrime categories.
- **Result**: Coarse `Accuracy = 0.8948`, `Macro-F1 = 0.6474`; Fine `Accuracy = 0.8860`; Cross-dataset (`scam_spam` -> `job_scams` + ads) `F1 = 0.4766`.

### 4.4 Model 3: Social Account Classifier (`src/models/social_clf.py`)
- **Algorithms**: Random Forest & XGBoost on `features_social.parquet` (`genuine` vs `bot/fake`).
- **Result**: Random Forest `Accuracy = 0.9916`, `F1 = 0.9915`.

### 4.5 Model 4: Anomaly / Candidate Detector (`src/models/anomaly.py`)
- **Algorithm**: `IsolationForest` (`n_estimators=200`, `contamination=0.10`) trained on infrastructure + temporal features, normalized to `[0, 1]` (`anomalous — candidate for investigation`).
- **Result**: `Precision@100 = 0.5800`, `Precision@500 = 0.5460`.

### 4.6 Threat Identification Fusion (`src/models/fusion.py`)
- **Algorithm**: Stacked `LogisticRegression` trained on `val` combining `[p_url, p_text, p_social, anomaly_score, has_url, is_social]`.
- **Result**: Held-out `test` `Precision = 0.9553`, `Recall = 0.9580`, `F1 = 0.9566`, `ROC-AUC = 0.9944`.

### 4.7 Campaign Correlation Engine (`src/campaign/`)
- **Algorithms**:
  1. `NearestNeighbors(metric="cosine")` on SBERT embeddings ($\ge 0.78$) to avoid $O(n^2)$ pairwise blowup.
  2. Heterogeneous **NetworkX** entity graph + **Louvain** community detection (`python-louvain`).
  3. **HDBSCAN** on fused `[SBERT, 0.35 * infra, 0.25 * temporal]` vectors.
  4. **Multi-Signal Ensemble**: Promotes a cluster to a **Candidate Campaign** only when $\ge 2$ independent signals agree.
- **Result**: `226` candidate campaigns discovered (`ARI = 0.0782`, `NMI = 0.5204`).

### 4.8 Risk Prioritisation (`src/risk/scoring.py`, `ranking_eval.py`)
- **Algorithm**: Transparent weighted linear combination (`0–100`) of model confidence (`0.25`), category impact (`0.20`), brand criticality (`0.15`), campaign size/growth (`0.15`), infra reuse (`0.10`), recency (`0.08`), and victim reach (`0.07`).
- **Result**: `NDCG@20 = 0.7352`, `Spearman rho = 0.7524`.

### 4.9 Emerging Trend Detection (`src/trends/emerging.py`)
- **Algorithms**: Weekly category time series with **EWMA** & **z-score** spike detection, **TF-IDF term-burst ratio** (`current / historical`), and **new-cluster detection**.
- **Result**: `4` new candidate campaigns detected in the current window (`recall = 0.2632`).

### 4.10 Real-Time Patrol, QR Scanning & CTI Export (`src/pipeline/patrol.py`, `src/cti/`, `dashboard/app.py`)
- **Live Scoring**: `PatrolEngine.score_item()` runs end-to-end on CPU (`mean = 171.70 ms` cached, `793.67 ms` uncached) and logs every classification/risk decision to `artifacts/logs/patrol_audit.jsonl`.
- **Media QR Scanning**: `cv2.QRCodeDetector()` decodes QR payloads from uploaded PNG/JPG posters and sampled MP4/MOV video frames.
- **CTI Export**: Validated **77-object STIX 2.1** bundle (`artifacts/stix/bundle.json`), **6** Jinja2 HTML campaign reports, `weekly_summary.html`, and `iocs.csv`.
