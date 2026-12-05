.PHONY: dev down lint format typecheck test check

dev:  ## Start Postgres, Qdrant and the API locally (offline: LLM__FAKE defaults to true)
	docker compose up --build

down:  ## Stop the local stack
	docker compose down

lint:  ## Ruff lint + format check + import contracts
	uv run ruff check .
	uv run ruff format --check .
	uv run lint-imports

format:  ## Apply ruff formatting and safe fixes
	uv run ruff format .
	uv run ruff check --fix .

typecheck:  ## mypy --strict on src/
	uv run mypy

test:  ## Offline tests with the coverage gate
	uv run pytest

check: lint typecheck test  ## Everything CI runs
