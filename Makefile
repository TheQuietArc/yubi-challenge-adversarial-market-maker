PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
PYTEST ?= $(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi)
IMAGE_NAME ?= yubi-market-maker:latest

.PHONY: run test benchmark lint docker-build docker-run clean

run:
	$(PYTHON) -m src.cli run --config configs/default.yaml

test:
	$(PYTEST) tests/

benchmark:
	$(PYTHON) -m src.cli run --config configs/default.yaml --benchmark

lint:
	$(PYTHON) -m ruff check src/ tests/

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	docker run --rm --network none -v $(PWD)/artifacts:/app/artifacts $(IMAGE_NAME)

clean:
	rm -rf .pytest_cache .hypothesis __pycache__ src/**/__pycache__ tests/**/__pycache__ artifacts/*.html
