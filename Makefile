.PHONY: install run clean

PYTHON ?= python3
VENV := .venv
PIP := $(VENV)/bin/pip

install:
	$(PIP) install -r requirements.txt

run:
	$(VENV)/bin/python main.py

clean:
	rm -rf temp/ output/ cache/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
