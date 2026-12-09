# Data Directory (`data/README.md`)

Raw datasets are stored in `data/raw/<source_name>/` (git-ignored).
If any dataset requires manual credentials (Kaggle) or is unavailable, the pipeline logs its status and uses the synthetic generator (`src/data/synthetic.py`) to fill that modality.

## Dataset Provenance & Status

| Key | Source | Status | Rows | Licence | Notes |
|---|---|---|---|---|---|
| `phiusiil` | [UCI ID 967](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset) | OK | 235,795 | CC BY 4.0 | Primary URL dataset (URL + 54 features + label) |
| `scam_spam` | [FredZhang7/all-scam-spam](https://huggingface.co/datasets/FredZhang7/all-scam-spam) | OK | 42,619 | See HF card | Text scam/spam vs benign messages |
| `job_scams` | [agnialf/Internship-Job-Scam-Dataset](https://huggingface.co/datasets/agnialf/Internship-Job-Scam-Dataset) | OK | 900 | See HF card | Fraudulent/suspicious/legitimate job & internship offers |
| `insta_bot` | [djsuriya19/instagram_bot_detection](https://huggingface.co/datasets/djsuriya19/instagram_bot_detection) | OK | 5,000 | See HF card | Social account bot/fake detection |
| `threat_intel` | [reloading01/threat-intelligence-dataset](https://github.com/reloading01/threat-intelligence-dataset) | OK |Repo | See GitHub | Taxonomy/documentation reference |
| `twibot22` | [LuoUndergradXJTU/TwiBot-22](https://github.com/LuoUndergradXJTU/TwiBot-22) | OK (repo) | Repo | MIT / Academic | Code/metadata cloned; synthetic graph subset used if full Zenodo data absent |
| `benign_logo` | Google Drive (30,649 benign pages) | Unavailable | 0 | Academic | `gdown` API mismatch / large archive; synthetic brand list + benign negatives used |
| `insta_fake` | [Kaggle](https://www.kaggle.com/datasets/free4ever1/instagram-fake-spammer-genuine-accounts) | Manual | 0 | Kaggle | Requires `KAGGLE_USERNAME`/`KAGGLE_KEY`; covered by `insta_bot` + synthetic |
| `sms_spam` | [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) | Manual | 0 | Kaggle | Requires `KAGGLE_USERNAME`/`KAGGLE_KEY`; covered by `scam_spam` + synthetic |
