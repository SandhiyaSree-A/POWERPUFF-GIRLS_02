# Technical Report: Methods, Tech Stack & Algorithms (`docs/TECHNICAL_REPORT.md`)

## 1. Tech Stack Overview

| Layer | Technologies | Purpose |
|---|---|---|
| **Core Data & ML** | Python 3.12, `pandas`, `numpy`, `scipy`, `scikit-learn`, `xgboost` | Data unification, feature engineering, classification, calibration, and evaluation |
| **NLP & Embeddings** | `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`), `TfidfVectorizer` | Multilingual semantic embeddings (384-dim) and n-gram text representations |
| **Graph & Clustering** | `networkx`, `python-louvain`, `hdbscan`, `pyvis` | Heterogeneous entity graph, community detection, density clustering, interactive visualization |
| **URL & Brand Analysis** | `tldextract`, `rapidfuzz` | Domain/TLD parsing and Levenshtein/fuzzy brand-impersonation matching |
| **Media & QR Scanning** | `opencv-python-headless` (`cv2.QRCodeDetector`, `cv2.VideoCapture`) | Decoding QR payloads from uploaded ad poster images and video frames |
| **CTI & Reporting** | `stix2`, `jinja2`, `markdown` | STIX 2.1 bundle generation/validation and HTML threat intelligence dossiers |
| **Dashboard & Testing** | `streamlit`, `plotly`, `pytest` | Interactive 7-page ThreatMesh web dashboard and automated unit/leakage tests |

---

## 2. Feature Engineering Methods

All feature extractors are implemented as `scikit-learn` (`BaseEstimator`, `TransformerMixin`) pipelines:

1. **URL Features** ([src/features/url_features.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/features/url_features.py)):
   - Lexical: URL length, dot/hyphen/digit/special-character counts, HTTPS flag, subdomain count, path/query lengths, IP-as-host regex, Shannon character entropy.
   - Impersonation & Risk: Suspicious keyword count (`login`, `verify`, `secure`, `bank`, `wallet`, etc.), high-risk TLD flag (`.xyz`, `.top`, `.club`, etc.), punycode (`xn--`), misleading brand name in subdomain/path, and `rapidfuzz.fuzz.ratio` similarity against known brand domains.
2. **Text Features** ([src/features/text_features.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/features/text_features.py)):
   - Lexical risk cues: Urgency, financial, reward, and credential-request keyword counts, exclamation count, ALL-CAPS ratio, embedded URL/phone regex counts, ASCII flag.
   - Dense & Sparse Representations: Word/char n-gram TF-IDF and disk-cached 384-dim multilingual SBERT embeddings (`artifacts/embeddings/sbert_unified.npy`).
3. **Infrastructure Features** ([src/features/infra_features.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/features/infra_features.py)):
   - Domain age (days), young-domain flag (`< 90` days), hosting ASN flag, suspicious nameserver flag, free-cert issuer flag, and shared-infrastructure counts (records sharing the same ASN, NS, or IP).
4. **Temporal Features** ([src/features/temporal_features.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/features/temporal_features.py)):
   - Observation count, active duration (hours), burst rate (`observations / duration_hours`), day-of-week, hour-of-day, and redirect-target flag.
5. **Social Account Features** ([src/features/social_features.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/features/social_features.py)):
   - Profile picture flag, username/fullname digit ratios, `name == username` flag, bio length, external URL flag, private flag, follower/following ratio, and posts-per-follower ratio.

---

## 3. Algorithms & Implementation Details

### A. Threat Detection & Classification (Models 1–4 + Fusion)
- **Model 1 — URL Classifier** ([src/models/url_clf.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/models/url_clf.py)): Compares **Logistic Regression**, **Random Forest**, and **XGBoost** on URL + infra features; calibrates the best model (**Random Forest**, `ROC-AUC = 0.9996`, `TPR = 1.0000`, `FPR = 0.0015`) using isotonic calibration (`CalibratedClassifierCV`) with threshold tuned for `FPR <= 1%`.
- **Model 2 — Text Classifier** ([src/models/text_clf.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/models/text_clf.py)): Compares **TF-IDF + LinearSVC** baseline against **SBERT + Logistic Regression** for both 4-class coarse (`normal`, `phishing`, `impersonation`, `scam`) and fine-grained cybercrime categories (`accuracy = 0.8948` coarse, `0.8860` fine).
- **Model 3 — Social Account Classifier** ([src/models/social_clf.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/models/social_clf.py)): **Random Forest** & **XGBoost** on behavioral/profile features (`accuracy = 0.9916`, `F1 = 0.9915`).
- **Model 4 — Anomaly Detector** ([src/models/anomaly.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/models/anomaly.py)): Unsupervised **Isolation Forest** on infrastructure + temporal features, outputting normalized `anomaly_score` in `[0, 1]` labeled as *candidate for investigation* (`P@100 = 0.5800`).
- **Threat Identification Fusion** ([src/models/fusion.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/models/fusion.py)): **Logistic Regression** meta-learner fitted on the validation split combining Model 1–4 probabilities (`Precision = 0.9553`, `Recall = 0.9580`, `F1 = 0.9566`, `ROC-AUC = 0.9944`).

### B. Candidate Campaign Correlation Engine
- **Blocked Vector Similarity** ([src/campaign/similarity.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/campaign/similarity.py)): `sklearn.neighbors.NearestNeighbors` (cosine metric) on SBERT embeddings to avoid $O(n^2)$ blowup.
- **Entity Graph & Louvain** ([src/campaign/graph_builder.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/campaign/graph_builder.py), [src/campaign/cluster.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/campaign/cluster.py)): Builds a NetworkX graph linking records, ASNs, nameservers, brands, and accounts, then runs **Louvain** community detection.
- **Fused Density Clustering (HDBSCAN)** ([src/campaign/cluster.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/campaign/cluster.py)): Clusters concatenated SBERT + scaled infra + temporal vectors.
- **Multi-Signal Ensemble** ([src/campaign/correlate.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/campaign/correlate.py)): Promotes a cluster to a **Candidate Campaign** only when $\ge 2$ independent signals agree (`226` candidate campaigns, `NMI = 0.5204`).

### C. Risk Prioritisation, Emerging Trends & Live Patrol
- **Risk Scoring** ([src/risk/scoring.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/risk/scoring.py)): Transparent weighted `0–100` score combining model confidence (`0.25`), category impact (`0.20`), brand criticality (`0.15`), campaign size/growth (`0.15`), infra reuse (`0.10`), recency (`0.08`), and victim reach (`0.07`), evaluated with `NDCG@20 = 0.7352` and `Spearman rho = 0.7524`.
- **Emerging Trends** ([src/trends/emerging.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/trends/emerging.py)): Weekly **EWMA** & **Z-score** spike detection, **TF-IDF term-burst ratio** between historical and current windows, and new-campaign detection.
- **Live Patrol & Audit Logging** ([src/pipeline/patrol.py](file:///c:/Users/sandh/Documents/Internal%20hack/cti-campaign-discovery/src/pipeline/patrol.py)): Scores live URLs, texts, and QR-decoded ad media in real time (`mean = 171.70 ms` cached) and logs every classification and risk score to `artifacts/logs/patrol_audit.jsonl`.
