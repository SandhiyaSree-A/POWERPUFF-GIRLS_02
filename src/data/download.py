"""Dataset acquisition module with caching and graceful fallback."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger("src.data.download")


def _mark_done(target_dir: Path, meta: dict[str, Any]) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    with open(target_dir / "_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def _is_cached(target_dir: Path) -> bool:
    meta_file = target_dir / "_meta.json"
    if not meta_file.exists():
        return False
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        return meta.get("status") == "OK"
    except Exception:
        return False


def download_scam_spam(raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """Download FredZhang7/all-scam-spam from HuggingFace."""
    out_dir = raw_dir / "scam_spam"
    if not force and _is_cached(out_dir):
        return json.loads((out_dir / "_meta.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from datasets import load_dataset

        ds = load_dataset("FredZhang7/all-scam-spam")
        frames = []
        for split_name, split_ds in ds.items():
            df = split_ds.to_pandas()
            df["hf_split"] = split_name
            frames.append(df)
        full_df = pd.concat(frames, ignore_index=True)
        out_path = out_dir / "scam_spam.parquet"
        full_df.to_parquet(out_path, index=False)
        meta = {
            "key": "scam_spam",
            "status": "OK",
            "rows": int(len(full_df)),
            "columns": list(full_df.columns),
            "source": "https://huggingface.co/datasets/FredZhang7/all-scam-spam",
            "licence": "See HuggingFace dataset card",
        }
        _mark_done(out_dir, meta)
        return meta
    except Exception as exc:
        logger.warning("scam_spam download failed: %s", exc)
        meta = {"key": "scam_spam", "status": "unavailable", "error": str(exc), "rows": 0}
        _mark_done(out_dir, meta)
        return meta


def download_benign_logo(raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """Download benign logo reference dataset from Google Drive IDs via gdown."""
    out_dir = raw_dir / "benign_logo"
    if not force and _is_cached(out_dir):
        return json.loads((out_dir / "_meta.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_ids = [
        "1yORUeSrF5vGcgxYrsCoqXcpOUHt-iHq_",
        "1bH3Yp6K1B37B_sS_MNMz7yvYcOhOu-J8",
        "1u56I0IHBgM9glNJl2wcLfaihp1L_U7eD",
    ]
    downloaded_files: list[str] = []
    errors: list[str] = []
    try:
        import gdown

        for gid in drive_ids:
            try:
                url = f"https://drive.google.com/uc?id={gid}"
                out_file = gdown.download(url, output=str(out_dir) + os.sep, quiet=True, fuzzy=True)
                if out_file:
                    downloaded_files.append(Path(out_file).name)
                else:
                    errors.append(f"gdown returned None for {gid}")
            except Exception as exc:
                errors.append(f"{gid}: {exc}")
        status = "OK" if downloaded_files else "unavailable"
        meta = {
            "key": "benign_logo",
            "status": status,
            "files": downloaded_files,
            "errors": errors,
            "rows": 0,
            "source": "Google Drive (benign_logo 30,649 pages)",
            "licence": "Academic / Research use",
        }
        _mark_done(out_dir, meta)
        return meta
    except Exception as exc:
        logger.warning("benign_logo download failed: %s", exc)
        meta = {"key": "benign_logo", "status": "unavailable", "error": str(exc), "rows": 0}
        _mark_done(out_dir, meta)
        return meta


def download_threat_intel(raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """Clone reloading01/threat-intelligence-dataset from GitHub."""
    out_dir = raw_dir / "threat_intel"
    if not force and _is_cached(out_dir):
        return json.loads((out_dir / "_meta.json").read_text(encoding="utf-8"))
    repo_dir = out_dir / "repo"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        if not repo_dir.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/reloading01/threat-intelligence-dataset.git", str(repo_dir)],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
        files = [str(p.relative_to(repo_dir)) for p in repo_dir.rglob("*") if p.is_file() and ".git" not in p.parts]
        meta = {
            "key": "threat_intel",
            "status": "OK",
            "files": files[:50],
            "file_count": len(files),
            "source": "https://github.com/reloading01/threat-intelligence-dataset",
            "licence": "See GitHub repository",
        }
        _mark_done(out_dir, meta)
        return meta
    except Exception as exc:
        logger.warning("threat_intel download failed: %s", exc)
        meta = {"key": "threat_intel", "status": "unavailable", "error": str(exc), "rows": 0}
        _mark_done(out_dir, meta)
        return meta


def download_job_scams(raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """Download agnialf/Internship-Job-Scam-Dataset from HuggingFace."""
    out_dir = raw_dir / "job_scams"
    if not force and _is_cached(out_dir):
        return json.loads((out_dir / "_meta.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from datasets import load_dataset

        ds = load_dataset("agnialf/Internship-Job-Scam-Dataset")
        frames = []
        for split_name, split_ds in ds.items():
            df = split_ds.to_pandas()
            df["hf_split"] = split_name
            frames.append(df)
        full_df = pd.concat(frames, ignore_index=True)
        full_df.to_parquet(out_dir / "job_scams.parquet", index=False)
        meta = {
            "key": "job_scams",
            "status": "OK",
            "rows": int(len(full_df)),
            "columns": list(full_df.columns),
            "source": "https://huggingface.co/datasets/agnialf/Internship-Job-Scam-Dataset",
            "licence": "See HuggingFace dataset card",
        }
        _mark_done(out_dir, meta)
        return meta
    except Exception as exc:
        logger.warning("job_scams download failed: %s", exc)
        meta = {"key": "job_scams", "status": "unavailable", "error": str(exc), "rows": 0}
        _mark_done(out_dir, meta)
        return meta


def _download_kaggle_dataset(key: str, slug: str, out_dir: Path, force: bool = False) -> dict[str, Any]:
    if not force and _is_cached(out_dir):
        return json.loads((out_dir / "_meta.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    user = os.environ.get("KAGGLE_USERNAME")
    kkey = os.environ.get("KAGGLE_KEY")
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not ((user and kkey) or kaggle_json.exists()):
        msg = (
            f"Kaggle credentials not found for '{key}' ({slug}). "
            f"Set KAGGLE_USERNAME and KAGGLE_KEY or place kaggle.json in ~/.kaggle/, "
            f"then download manually from https://www.kaggle.com/datasets/{slug} into {out_dir}"
        )
        logger.warning(msg)
        meta = {"key": key, "status": "manual", "instructions": msg, "rows": 0, "source": f"https://www.kaggle.com/datasets/{slug}"}
        _mark_done(out_dir, meta)
        return meta
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", slug, "-p", str(out_dir), "--unzip"],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        files = [p.name for p in out_dir.iterdir() if p.is_file() and p.name != "_meta.json"]
        meta = {"key": key, "status": "OK", "files": files, "source": f"https://www.kaggle.com/datasets/{slug}", "licence": "See Kaggle"}
        _mark_done(out_dir, meta)
        return meta
    except Exception as exc:
        logger.warning("Kaggle download failed for %s: %s", key, exc)
        meta = {"key": key, "status": "unavailable", "error": str(exc), "rows": 0}
        _mark_done(out_dir, meta)
        return meta


def download_insta_fake(raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """Download Instagram fake/spammer/genuine accounts from Kaggle."""
    return _download_kaggle_dataset("insta_fake", "free4ever1/instagram-fake-spammer-genuine-accounts", raw_dir / "insta_fake", force=force)


def download_sms_spam(raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """Download UCI SMS Spam Collection from Kaggle."""
    return _download_kaggle_dataset("sms_spam", "uciml/sms-spam-collection-dataset", raw_dir / "sms_spam", force=force)


def download_insta_bot(raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """Download djsuriya19/instagram_bot_detection from HuggingFace."""
    out_dir = raw_dir / "insta_bot"
    if not force and _is_cached(out_dir):
        return json.loads((out_dir / "_meta.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from datasets import load_dataset

        ds = load_dataset("djsuriya19/instagram_bot_detection")
        frames = []
        for split_name, split_ds in ds.items():
            df = split_ds.to_pandas()
            df["hf_split"] = split_name
            frames.append(df)
        full_df = pd.concat(frames, ignore_index=True)
        full_df.to_parquet(out_dir / "insta_bot.parquet", index=False)
        meta = {
            "key": "insta_bot",
            "status": "OK",
            "rows": int(len(full_df)),
            "columns": list(full_df.columns),
            "source": "https://huggingface.co/datasets/djsuriya19/instagram_bot_detection",
            "licence": "See HuggingFace dataset card",
        }
        _mark_done(out_dir, meta)
        return meta
    except Exception as exc:
        logger.warning("insta_bot download failed: %s", exc)
        meta = {"key": "insta_bot", "status": "unavailable", "error": str(exc), "rows": 0}
        _mark_done(out_dir, meta)
        return meta


def download_twibot22(raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """Clone TwiBot-22 repository (metadata/sample; full graph requires external request)."""
    out_dir = raw_dir / "twibot22"
    if not force and _is_cached(out_dir):
        return json.loads((out_dir / "_meta.json").read_text(encoding="utf-8"))
    repo_dir = out_dir / "repo"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        if not repo_dir.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/LuoUndergradXJTU/TwiBot-22.git", str(repo_dir)],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
        files = [str(p.relative_to(repo_dir)) for p in repo_dir.rglob("*") if p.is_file() and ".git" not in p.parts]
        meta = {
            "key": "twibot22",
            "status": "OK",
            "file_count": len(files),
            "note": "Repo cloned; full TwiBot-22 data requires Zenodo/author download, using subset/synthetic graph fallback if data files absent.",
            "source": "https://github.com/LuoUndergradXJTU/TwiBot-22",
            "licence": "MIT / Academic",
        }
        _mark_done(out_dir, meta)
        return meta
    except Exception as exc:
        logger.warning("twibot22 download failed: %s", exc)
        meta = {"key": "twibot22", "status": "unavailable", "error": str(exc), "rows": 0}
        _mark_done(out_dir, meta)
        return meta


def download_phiusiil(raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """Download PhiUSIIL Phishing URL Dataset (UCI ID 967)."""
    out_dir = raw_dir / "phiusiil"
    if not force and _is_cached(out_dir):
        return json.loads((out_dir / "_meta.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=967)
        X = ds.data.features
        y = ds.data.targets
        df = pd.concat([X, y], axis=1)
        df.to_parquet(out_dir / "phiusiil.parquet", index=False)
        meta = {
            "key": "phiusiil",
            "status": "OK",
            "rows": int(len(df)),
            "columns": list(df.columns),
            "source": "https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset",
            "licence": "CC BY 4.0",
        }
        _mark_done(out_dir, meta)
        return meta
    except Exception as exc:
        logger.warning("phiusiil ucimlrepo failed (%s); trying direct zip fallback", exc)
        try:
            import io
            import zipfile
            import requests

            url = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                zf.extractall(out_dir)
            csv_files = list(out_dir.glob("*.csv"))
            df = pd.read_csv(csv_files[0])
            df.to_parquet(out_dir / "phiusiil.parquet", index=False)
            meta = {
                "key": "phiusiil",
                "status": "OK",
                "rows": int(len(df)),
                "columns": list(df.columns),
                "source": url,
                "licence": "CC BY 4.0",
            }
            _mark_done(out_dir, meta)
            return meta
        except Exception as exc2:
            logger.warning("phiusiil fallback failed: %s", exc2)
            meta = {"key": "phiusiil", "status": "unavailable", "error": f"{exc} | {exc2}", "rows": 0}
            _mark_done(out_dir, meta)
            return meta


def run_all(force: bool = False) -> list[dict[str, Any]]:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    downloaders = [
        download_phiusiil,
        download_scam_spam,
        download_job_scams,
        download_insta_bot,
        download_threat_intel,
        download_benign_logo,
        download_insta_fake,
        download_sms_spam,
        download_twibot22,
    ]
    results = []
    for fn in downloaders:
        t0 = time.time()
        logger.info("Running %s ...", fn.__name__)
        res = fn(raw_dir, force=force)
        res["elapsed_s"] = round(time.time() - t0, 2)
        results.append(res)
        logger.info("Finished %s -> status=%s", res["key"], res["status"])

    with open(raw_dir / "download_manifest.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download public CTI datasets.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if cached.")
    args = parser.parse_args()
    run_all(force=args.force)
