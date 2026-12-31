# Results are computed with Python 3.12 and the exact versions in requirements.lock.
PYTHON ?= python3.12
VENV   ?= .venv
BIN    := $(VENV)/bin
JOBS   ?= 4

.PHONY: help install lock lint format test registry verify-registry corpus corpus-check flores results report check clean

help:
	@echo "make install  create $(VENV) with the pinned versions (requirements.lock)"
	@echo "make lock     re-pin requirements.lock from the current $(VENV)"
	@echo "make lint     ruff check + format check"
	@echo "make format   ruff format + autofix"
	@echo "make test     pytest"
	@echo "make registry validate tokenizers.yaml (no network)"
	@echo "make verify-registry  check every entry on the Hub and load the ready ones (downloads tokenizer files)"
	@echo "make corpus   build the test corpus from the pinned sources (downloads ~620 MB once)"
	@echo "make corpus-check  rebuild the corpus elsewhere and fail if a committed file would change"
	@echo "make flores   fetch FLORES+ devtest RO/EN (gated: needs a Hugging Face token)"
	@echo "make results  count every ready tokenizer whose counts are stale (JOBS=$(JOBS) in parallel), then report"
	@echo "make report   rebuild results/summary.md and the tokenizer pages from the stored counts"
	@echo "make check    lint + test + registry (what CI runs)"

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

registry:
	$(BIN)/python -m bakeoff.registry

verify-registry:
	$(BIN)/python -m bakeoff.registry --verify

corpus:
	$(BIN)/python -m bakeoff.corpus

corpus-check:
	$(BIN)/python -m bakeoff.corpus --check

flores:
	$(BIN)/python -m bakeoff.flores

results:
	$(BIN)/python -m bakeoff.run --jobs $(JOBS)
	$(BIN)/python -m bakeoff.report

report:
	$(BIN)/python -m bakeoff.report

check: lint test registry

clean:
	rm -rf .pytest_cache .ruff_cache .hypothesis build dist *.egg-info
