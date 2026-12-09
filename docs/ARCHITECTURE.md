# System Architecture (`docs/ARCHITECTURE.md`)

```mermaid
flowchart LR
    A[Public Datasets + Synthetic Layer] --> B[Unified Schema Parquet]
    B --> C[Feature Extractors: URL, Text/SBERT, Infra, Temporal, Social]
    C --> D[Anti-Leakage Grouped & Time Splits]
    D --> E1[Model 1: URL Classifier]
    D --> E2[Model 2: Text Classifier]
    D --> E3[Model 3: Social Bot Classifier]
    D --> E4[Model 4: Isolation Forest Anomaly]
    E1 & E2 & E3 & E4 --> F[Threat Identification Fusion]
    F --> G[Campaign Correlation Engine: Blocked Sim + Graph + HDBSCAN/Louvain]
    G --> H[Risk Prioritisation 0-100]
    G --> I[Emerging Trend Detection]
    H & I --> J[STIX 2.1 Bundle + Jinja2 CTI Reports]
    H & I & J --> K[8-Page Streamlit Dashboard]
```
