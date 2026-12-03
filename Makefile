.PHONY: install reproduce test lint clean

install:            ## install the dependencies (PyTorch included)
	pip install -r requirements-dev.txt

reproduce:          ## run every notebook in order; outputs/ holds the figures, tables and results
	python scripts/run_pipeline.py

test:               ## unit and regression tests
	python -m pytest

lint:
	ruff check src tests scripts notebooks

clean:
	rm -rf outputs .pytest_cache .ruff_cache
