# Pretrained Models Registry (`docs/PRETRAINED_MODELS.md`)

| Key | Slot | Hugging Face ID | Revision | Licence | Status | Notes |
|---|---|---|---|---|---|---|
| `m1_url_main` | M1 URL | `ealvaradob/bert-phishing-url` | `1a87f6979f68` | Apache-2.0 / HF Card | `failed` | Network/DNS timeout during download; skipped gracefully |
| `m1_url_tiny` | M1 URL | `CrabInHoney/urlbert-tiny-v3-phishing-classifier` | `unknown` | MIT / HF Card | `failed` | Network/DNS unavailable; skipped gracefully |
| `m2_text_phish` | M2 Text | `ealvaradob/bert-phishing-text` | `unknown` | Apache-2.0 / HF Card | `failed` | Network/DNS unavailable; skipped gracefully |
| `m2_text_spam` | M2 Text | `mrm8488/bert-tiny-finetuned-sms-spam-detection` | `unknown` | MIT / HF Card | `failed` | Network/DNS unavailable; skipped gracefully |
| `m3_social_xbot` | M3 Social | `prithivMLmods/x-bot-profile-detection` | `unknown` | Apache-2.0 / HF Card | `failed` | Network/DNS unavailable; skipped gracefully |
| `m4_sbert_emb` | M4 Anomaly | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | cached | Apache-2.0 | `OK (cached)` | Used for SBERT PCA-24 anomaly detection comparison |
