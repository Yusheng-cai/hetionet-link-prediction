.PHONY: test lint smoke notebooks

test:
	pytest -v

lint:
	ruff check src tests scripts

smoke:
	python scripts/run_smoke.py

notebooks:
	python scripts/create_notebooks.py
