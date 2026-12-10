"""Download and verify Hugging Face pretrained models from configs/pretrained.yaml."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from src.utils.config import REPO_ROOT
from src.utils.logging_utils import get_logger

logger = get_logger("src.models.pretrained.download_models")


def download_all() -> list[dict[str, Any]]:
    cfg_path = REPO_ROOT / "configs" / "pretrained.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cache_dir = REPO_ROOT / "artifacts" / "pretrained_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    api = HfApi()
    results: list[dict[str, Any]] = []

    for key, spec in cfg["models"].items():
        repo_id = spec["repo_id"]
        status = "failed"
        revision = "unknown"
        licence = "unknown"
        error = ""

        for cand in [repo_id, spec.get("fallback_repo_id")]:
            if not cand:
                continue
            try:
                info = api.model_info(cand)
                revision = str(info.sha or "main")[:12]
                card_data = getattr(info, "card_data", None)
                if card_data and getattr(card_data, "license", None):
                    licence = str(card_data.license)
                AutoTokenizer.from_pretrained(cand)
                AutoModelForSequenceClassification.from_pretrained(cand, low_cpu_mem_usage=False)
                repo_id = cand
                status = "OK"
                break
            except Exception as exc:
                error = str(exc)[:180]
                logger.warning("Failed to download %s: %s", cand, error)

        results.append({
            "key": key,
            "slot": spec["slot"],
            "repo_id": repo_id,
            "status": status,
            "revision": revision,
            "licence": licence,
            "error": error,
        })

    (cache_dir / "download_status.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== PRETRAINED MODEL DOWNLOAD STATUS ===")
    for r in results:
        print(f"{r['key']:15s} | {r['slot']:12s} | {r['status']:6s} | rev={r['revision']} | {r['repo_id']}")
    return results


if __name__ == "__main__":
    download_all()
