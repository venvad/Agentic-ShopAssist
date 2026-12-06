import pytest
import structlog

from evals.cli import generate_seed, main
from shopassist.config import LLMSettings, MissingAPIKeyError, Settings


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--collection-version", "0"],
        ["run", "--collection-version", "-1"],
        ["generate-seed", "--rows", "0"],
    ],
)
def test_counts_below_one_are_usage_errors(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(argv)

    assert exit_info.value.code == 2
    assert "must be 1 or more" in capsys.readouterr().err


async def test_generate_seed_requires_openai_key_even_offline() -> None:
    settings = Settings(_env_file=None, llm=LLMSettings(fake=True), openai_api_key=None)

    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        await generate_seed(settings, rows=5)


@pytest.mark.parametrize(
    "suite", ["routing", "tool_calls", "routing_holdout", "tool_calls_holdout"]
)
def test_model_suites_are_skipped_offline(
    suite: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM__FAKE", "true")
    try:
        assert main(["run", "--suite-filter", suite]) == 0
    finally:
        structlog.reset_defaults()

    assert capsys.readouterr().out.splitlines()[-1].startswith(f"{suite}: skipped")
