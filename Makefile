IMAGE ?= yubi-bond-engine

.PHONY: run test local docker-test

# ONE-COMMAND EXECUTION: build the pinned container and run the full pipeline on the sample data
run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

# run the automated test-suite (unit, edge-case, invariant, property) in the same container
docker-test:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) pytest

# without Docker (needs Python 3.12): creates .venv from the pinned requirements
local:
	python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
	PYTHONPATH=src .venv/bin/python -m bondengine run

test:
	PYTHONPATH=src .venv/bin/python -m pytest
