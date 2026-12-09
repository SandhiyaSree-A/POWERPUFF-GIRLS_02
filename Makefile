PYTHON ?= python

.PHONY: data unify features split train campaigns rank trends report patrol-demo dashboard eval all test

data:
	$(PYTHON) -m src.data.download

unify:
	$(PYTHON) -m src.data.unify

features:
	$(PYTHON) -m src.features.build_all

split:
	$(PYTHON) -m src.data.split

train:
	$(PYTHON) -m src.models.url_clf
	$(PYTHON) -m src.models.text_clf
	$(PYTHON) -m src.models.social_clf
	$(PYTHON) -m src.models.anomaly
	$(PYTHON) -m src.models.fusion

campaigns:
	$(PYTHON) -m src.campaign.correlate

rank:
	$(PYTHON) -m src.risk.scoring
	$(PYTHON) -m src.risk.ranking_eval

trends:
	$(PYTHON) -m src.trends.emerging

report:
	$(PYTHON) -m src.cti.stix_export
	$(PYTHON) -m src.cti.report

patrol-demo:
	$(PYTHON) -m src.pipeline.latency

dashboard:
	streamlit run dashboard/app.py

eval:
	$(PYTHON) -m src.eval.metrics

test:
	pytest -q

all: data unify features split train campaigns rank trends report patrol-demo eval
