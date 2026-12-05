import asyncio
import json
from typing import Any

import pytest
from qdrant_client import AsyncQdrantClient

from shopassist.config import Settings
from shopassist.infra.db import Pool
from shopassist.ingestion import cli
from shopassist.ingestion.cli import main
from tests.integration.conftest import TEST_REVIEW_CAP

FIXTURE_ARGS = [
    "--products",
    "tests/fixtures/products.jsonl",
    "--reviews",
    "tests/fixtures/reviews.jsonl",
]


@pytest.fixture(autouse=True)
def cli_env(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    # Environment variables win over any local .env file.
    monkeypatch.setenv("LLM__FAKE", "true")
    monkeypatch.setenv("DB__DSN", settings.db.dsn)
    monkeypatch.setenv("QDRANT__URL", settings.qdrant.url)
    monkeypatch.setenv("INGEST__MAX_REVIEWS_PER_PRODUCT", str(TEST_REVIEW_CAP))
    # Configuring structlog here would cache loggers bound to pytest's capture file, which
    # later tests would then write to after it's closed.
    monkeypatch.setattr(cli, "configure_logging", lambda *_: None)


async def _cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, Any, str]:
    """Run the CLI; returns the exit code, the report (the last stdout line) and stderr."""
    # main() runs its own event loop, so it can't share the test's.
    code = await asyncio.to_thread(main, list(argv))
    captured = capsys.readouterr()
    report = json.loads(captured.out.splitlines()[-1]) if code == 0 else None
    return code, report, captured.err


async def test_seed_flow_ingests_seeds_and_switches_aliases(
    capsys: pytest.CaptureFixture[str], pool: Pool, qdrant: AsyncQdrantClient
) -> None:
    code, report, _ = await _cli(capsys, "ingest", "--version", "1", *FIXTURE_ARGS)
    assert code == 0
    assert report["points"] == {"products_v1": 30, "reviews_v1": 153}

    code, report, _ = await _cli(capsys, "seed-inventory")
    assert (code, report) == (0, {"warehouses": 3, "stock_rows_inserted": 90})

    code, report, _ = await _cli(capsys, "alias", "--version", "1")
    assert report == {"aliases": {"products": "products_v1", "reviews": "reviews_v1"}}


async def test_alias_to_a_missing_version_exits_with_an_error(
    capsys: pytest.CaptureFixture[str], qdrant: AsyncQdrantClient
) -> None:
    code, _, err = await _cli(capsys, "alias", "--version", "9")

    assert code == 1
    assert "products_v9" in err


async def test_catalog_only(capsys: pytest.CaptureFixture[str], pool: Pool) -> None:
    code, report, _ = await _cli(
        capsys, "ingest", "--catalog-only", "--products", "tests/fixtures/products.jsonl"
    )

    assert code == 0
    assert report["products"] == 32


def test_ingest_without_a_version_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["ingest"])

    assert exc.value.code == 2


async def test_alias_needs_no_database(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, qdrant: AsyncQdrantClient
) -> None:
    code, _, _ = await _cli(capsys, "ingest", "--version", "1", *FIXTURE_ARGS)
    assert code == 0

    def no_pool(*_: object) -> None:
        raise AssertionError

    monkeypatch.setattr(cli.db, "create_pool", no_pool)

    code, report, _ = await _cli(capsys, "alias", "--version", "1")

    assert code == 0
    assert report == {"aliases": {"products": "products_v1", "reviews": "reviews_v1"}}


async def test_missing_input_file_exits_with_an_error(
    capsys: pytest.CaptureFixture[str], pool: Pool
) -> None:
    code, _, err = await _cli(capsys, "ingest", "--catalog-only", "--products", "nope.jsonl")

    assert code == 1
    assert "nope.jsonl" in err


async def test_real_ingest_without_an_openai_key_exits_with_an_error(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM__FAKE", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "")  # also overrides any key in a local .env

    code, _, err = await _cli(capsys, "ingest", "--version", "1", *FIXTURE_ARGS)

    assert code == 1
    assert "OPENAI_API_KEY" in err


@pytest.mark.parametrize("version", ["0", "-5"])
def test_version_must_be_positive(version: str) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["alias", "--version", version])

    assert exc.value.code == 2
