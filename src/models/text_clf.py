"""Model 2: Text classifier (TF-IDF + LinearSVC baseline and SBERT + LogReg) with cross-dataset eval."""
from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.utils.config import load_config, resolve_path, set_global_seed
from src.utils.logging_utils import get_logger

logger = get_logger("src.models.text_clf")


def _to_coarse(cat: str) -> str:
    if cat == "benign":
        return "normal"
    if cat in {"phishing"}:
        return "phishing"
    if cat in {"brand_impersonation"}:
        return "impersonation"
    return "scam"


def run_text_clf() -> dict[str, Any]:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    emb_dir = resolve_path(cfg["paths"]["embeddings_cache"])

    df = pd.read_parquet(proc_dir / "unified.parquet")
    splits = pd.read_parquet(proc_dir / "splits.parquet")
    emb = np.load(emb_dir / "sbert_unified.npy")

    mask = df["modality"].isin(["message", "ad", "social_post", "webpage"])
    sub = df.loc[mask].reset_index(drop=True)
    sub_emb = emb[mask.to_numpy()]
    sp = splits.loc[mask, "split"].to_numpy()

    y_fine = sub["label_category"].to_numpy()
    y_coarse = np.array([_to_coarse(c) for c in y_fine])
    texts = sub["raw_text"].fillna("").astype(str).tolist()

    tr, te = sp == "train", sp == "test"

    # 1. Baseline: TF-IDF + LinearSVC (coarse)
    tfidf_svm = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=int(cfg["models"]["text"]["tfidf_max_features"]), ngram_range=(1, 2))),
        ("svm", LinearSVC(C=float(cfg["models"]["text"]["svm_c"]), class_weight="balanced", random_state=seed)),
    ])
    tfidf_svm.fit([texts[i] for i in np.where(tr)[0]], y_coarse[tr])
    pred_svm = tfidf_svm.predict([texts[i] for i in np.where(te)[0]])

    # 2. SBERT + LogReg (coarse & fine)
    sbert_coarse = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    sbert_coarse.fit(sub_emb[tr], y_coarse[tr])
    pred_sbert_coarse = sbert_coarse.predict(sub_emb[te])

    sbert_fine = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    sbert_fine.fit(sub_emb[tr], y_fine[tr])
    pred_sbert_fine = sbert_fine.predict(sub_emb[te])

    # 3. Cross-dataset test: train on scam_spam, test on job_scams + synthetic ads
    scam_mask = (sub["source_dataset"] == "scam_spam").to_numpy()
    cross_mask = sub["source_dataset"].isin(["job_scams", "synthetic_campaign"]).to_numpy()
    cross_acc, cross_f1 = 0.0, 0.0
    if scam_mask.sum() > 50 and cross_mask.sum() > 50:
        y_bin = (sub["label_binary"] == "malicious").astype(int).to_numpy()
        cross_clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        cross_clf.fit(sub_emb[scam_mask], y_bin[scam_mask])
        cross_pred = cross_clf.predict(sub_emb[cross_mask])
        cross_acc = float(accuracy_score(y_bin[cross_mask], cross_pred))
        cross_f1 = float(f1_score(y_bin[cross_mask], cross_pred, average="macro"))

    joblib.dump({"sbert_coarse": sbert_coarse, "sbert_fine": sbert_fine, "tfidf_svm": tfidf_svm}, models_dir / "text_clf.joblib")

    metrics = {
        "tfidf_svm_coarse": {
            "accuracy": float(accuracy_score(y_coarse[te], pred_svm)),
            "macro_f1": float(f1_score(y_coarse[te], pred_svm, average="macro")),
        },
        "sbert_logreg_coarse": {
            "accuracy": float(accuracy_score(y_coarse[te], pred_sbert_coarse)),
            "macro_f1": float(f1_score(y_coarse[te], pred_sbert_coarse, average="macro")),
            "classification_report": classification_report(y_coarse[te], pred_sbert_coarse, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y_coarse[te], pred_sbert_coarse).tolist(),
        },
        "sbert_logreg_fine": {
            "accuracy": float(accuracy_score(y_fine[te], pred_sbert_fine)),
            "macro_f1": float(f1_score(y_fine[te], pred_sbert_fine, average="macro")),
            "classification_report": classification_report(y_fine[te], pred_sbert_fine, output_dict=True, zero_division=0),
        },
        "cross_dataset_scam_to_jobs_and_ads": {
            "accuracy": cross_acc,
            "macro_f1": cross_f1,
        },
    }
    with open(metrics_dir / "text_clf.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info(
        "Text classifier SBERT coarse acc=%.4f macro_f1=%.4f | fine acc=%.4f | cross-dataset f1=%.4f",
        metrics["sbert_logreg_coarse"]["accuracy"],
        metrics["sbert_logreg_coarse"]["macro_f1"],
        metrics["sbert_logreg_fine"]["accuracy"],
        cross_f1,
    )
    return metrics


if __name__ == "__main__":
    run_text_clf()
