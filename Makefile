# Results are computed with Python 3.12 and the exact versions in requirements.lock.
PYTHON ?= python3.12
VENV   ?= .venv
BIN    := $(VENV)/bin

.PHONY: help install lock lint format test check clean

help:
	@echo "make install  create $(VENV) with the pinned versions (requirements.lock)"
	@echo "make lock     re-pin requirements.lock from the current $(VENV)"
	@echo "make lint     ruff check + format check"
	@echo "make format   ruff format + autofix"
	@echo "make test     pytest"
	@echo "make check    lint + test (what CI runs)"

$(BIN)/python:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip

install: $(BIN)/python
	$(BIN)/pip install -r requirements.lock
	$(BIN)/pip install --no-deps -e .

lock: $(BIN)/python
	@echo "# Pinned for Python 3.12. Regenerate with: make lock" > requirements.lock
	$(BIN)/pip freeze --exclude-editable | grep -v -E '^(pip|setuptools|wheel)==' >> requirements.lock

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

test:
	$(BIN)/python -m pytest

check: lint test

clean:
	rm -rf .pytest_cache .ruff_cache .hypothesis build dist *.egg-info
