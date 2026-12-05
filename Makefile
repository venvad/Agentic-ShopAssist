.PHONY: dev down lint format typecheck test audit image check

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

audit:  ## pip-audit every locked package (runtime and dev) against known vulnerabilities
	uv export --frozen --all-groups --no-emit-project --format requirements-txt --quiet \
		| uv run pip-audit --requirement /dev/stdin --disable-pip --strict --progress-spinner off

image:  ## Build the API image (scanned by Trivy in CI)
	docker build --pull -f docker/api.Dockerfile -t shopassist-api:local .

check: lint typecheck test  ## Everything the required CI checks run (audit is advisory until M8)
