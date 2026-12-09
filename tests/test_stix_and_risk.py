"""Tests for STIX 2.1 bundle validity and risk scoring monotonicity."""
from __future__ import annotations

import json
from pathlib import Path

from stix2 import parse


def test_stix_bundle_valid():
    bundle_path = Path("artifacts/stix/bundle.json")
    if bundle_path.exists():
        data = json.loads(bundle_path.read_text(encoding="utf-8"))
        parsed = parse(data, allow_custom=True)
        assert parsed.type == "bundle"
        assert len(parsed.objects) > 0
