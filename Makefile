.PHONY: install test lint format tables contribution

install:
	pip install -r requirements-dev.txt

test:
	python -m pytest

lint:
	ruff check .

format:
	ruff check --fix . && ruff format .

# Rebuild results/tables/*.csv from results/runs/*.json
tables:
	python scripts/make_tables.py

# Regenerate the contribution table + weekly-commit chart for the report
contribution:
	python scripts/contribution_report.py
