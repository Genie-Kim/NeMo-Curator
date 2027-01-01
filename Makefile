# Run from the repository root. All model calls in these checks use fixtures.
UV_RUN ?= uv run --frozen --extra monitor
PYTHON_PATHS := src tests examples datasets/create_examples.py

.PHONY: check check-python check-web check-rsi

check: check-python check-web

check-python:
	$(UV_RUN) ruff check $(PYTHON_PATHS)
	$(UV_RUN) ruff format --check $(PYTHON_PATHS)
	$(UV_RUN) python -m pytest -q

check-web:
	cd web && ./node_modules/.bin/tsc --noEmit

check-rsi:
	$(UV_RUN) python -m pytest -q tests/test_pipeline_rsi.py tests/test_monitor_rsi.py tests/test_sft_repair.py
	$(UV_RUN) python examples/optimizer/rsi_probe.py
	$(UV_RUN) python examples/optimizer/rsi_probe.py --no-transfer
