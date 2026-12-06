PYTHON ?= python

.PHONY: install generate train monitor serve test lint clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

generate:
	$(PYTHON) -m src.data.generate_data

train:
	$(PYTHON) -m src.training.train

monitor:
	$(PYTHON) -m src.monitoring.drift_monitor

serve:
	$(PYTHON) -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	$(PYTHON) -m pytest tests/ -v

lint:
	$(PYTHON) -m ruff check src tests

clean:
	rm -rf mlruns mlartifacts artifacts/*.joblib artifacts/inference_log.jsonl .pytest_cache .ruff_cache
