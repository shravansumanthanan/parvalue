.PHONY: sync test run serve lint docker-build docker-run

sync:
	uv sync --frozen --extra dev

run:
	uv run python -m parvalue.cli

test:
	uv run pytest

serve:
	uv run uvicorn parvalue.api:app --host 0.0.0.0 --port 8000

lint:
	uv run ruff check src tests

docker-build:
	docker build -t parvalue:latest .

docker-run: docker-build
	docker run --rm -p 8000:8000 parvalue:latest
