"""Configuration loader and seed utilities."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and resolve relative paths against repo root."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else REPO_ROOT / p


def set_global_seed(seed: int = 42) -> None:
    """Fix Python, NumPy, and environment random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
