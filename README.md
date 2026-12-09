# AI-Powered Cyber Threat Intelligence & Campaign Discovery System

An intelligent digital patrolling system that analyses public digital content (URLs, ads, messages, social accounts), detects cyber threats, **discovers recurring candidate campaigns across sources**, prioritises threats by risk, detects emerging trends, and exports **STIX 2.1** bundles and evidence-backed **CTI reports** with an interactive **Streamlit** dashboard.

## Quickstart (One-Command Run)
```bash
pip install -r requirements.txt
# Linux/macOS:
make all
# Windows PowerShell:
python scripts/run_stage.py all
```

Launch the interactive dashboard:
```bash
python -m streamlit run dashboard/app.py
```

Run tests:
```bash
python -m pytest -q
```

## Architecture
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/METRICS.md](docs/METRICS.md).
