"""Stage runner for environments without GNU make (e.g. Windows PowerShell)."""
from __future__ import annotations

import argparse
import subprocess
import sys

STAGES: dict[str, list[list[str]]] = {
    "data": [[sys.executable, "-m", "src.data.download"]],
    "unify": [[sys.executable, "-m", "src.data.unify"]],
    "features": [[sys.executable, "-m", "src.features.build_all"]],
    "split": [[sys.executable, "-m", "src.data.split"]],
    "train": [
        [sys.executable, "-m", "src.models.url_clf"],
        [sys.executable, "-m", "src.models.text_clf"],
        [sys.executable, "-m", "src.models.social_clf"],
        [sys.executable, "-m", "src.models.anomaly"],
        [sys.executable, "-m", "src.models.fusion"],
    ],
    "campaigns": [[sys.executable, "-m", "src.campaign.correlate"]],
    "rank": [
        [sys.executable, "-m", "src.risk.scoring"],
        [sys.executable, "-m", "src.risk.ranking_eval"],
    ],
    "trends": [[sys.executable, "-m", "src.trends.emerging"]],
    "report": [
        [sys.executable, "-m", "src.cti.stix_export"],
        [sys.executable, "-m", "src.cti.report"],
    ],
    "patrol-demo": [[sys.executable, "-m", "src.pipeline.latency"]],
    "eval": [[sys.executable, "-m", "src.eval.metrics"]],
    "test": [[sys.executable, "-m", "pytest", "-q"]],
    "dashboard": [[sys.executable, "-m", "streamlit", "run", "dashboard/app.py"]],
}
STAGES["all"] = (
    STAGES["data"]
    + STAGES["unify"]
    + STAGES["features"]
    + STAGES["split"]
    + STAGES["train"]
    + STAGES["campaigns"]
    + STAGES["rank"]
    + STAGES["trends"]
    + STAGES["report"]
    + STAGES["patrol-demo"]
    + STAGES["eval"]
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CTI pipeline stages.")
    parser.add_argument("stage", choices=list(STAGES.keys()))
    args = parser.parse_args()
    for cmd in STAGES[args.stage]:
        print(f">>> Running: {' '.join(cmd)}")
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            sys.exit(res.returncode)


if __name__ == "__main__":
    main()
