# Build stage: resolve dependencies from the lockfile into /app/.venv and fetch the BM25 model.
FROM python:3.14-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.24 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY src ./src
RUN uv sync --frozen --no-default-groups
# Baked into the image so a task never downloads it from Hugging Face at startup.
RUN .venv/bin/python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding('Qdrant/bm25')"

# Runtime stage: the virtualenv, the source, the model and the migrations, run as a non-root user.
# The same image runs the API and the one-off migration task (`alembic upgrade head`).
FROM python:3.14-slim
# Apply Debian security fixes published since the base image was built, and remove pip:
# nothing installs packages at runtime, and pip's vendored libraries carry their own CVEs.
RUN apt-get update \
    && apt-get upgrade --yes --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip uninstall --yes --no-input pip \
    && useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build --chown=app:app /app/.venv ./.venv
COPY --from=build --chown=app:app /app/src ./src
COPY --from=build --chown=app:app /app/.cache/fastembed ./.cache/fastembed
COPY --chown=app:app migrations ./migrations
COPY --chown=app:app alembic.ini ./
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed HF_HUB_OFFLINE=1
USER app
EXPOSE 8000
# The 65 s grace period lets a turn in progress (at most AGENT__TURN_TIMEOUT_S = 60 s) finish
# when ECS stops the task during a deploy.
CMD ["uvicorn", "shopassist.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "65", "--no-access-log"]
