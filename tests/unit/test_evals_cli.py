from pathlib import Path

import pytest
import structlog
from pydantic import SecretStr

from evals import cli
from evals.cli import main
from evals.datasets import generate_seed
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
        await generate_seed(settings, "retrieval", rows=5)


@pytest.mark.parametrize(
    "suite",
    ["routing", "tool_calls", "generation", "turns", "trajectories"],
)
def test_model_only_run_is_skipped_offline_and_cannot_pass(
    suite: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM__FAKE", "true")
    monkeypatch.setattr(cli, "SUMMARY", tmp_path / "summary.md")
    try:
        assert main(["run", "--suite-filter", suite]) == 1
    finally:
        structlog.reset_defaults()

    out = capsys.readouterr().out
    assert "**SKIPPED**" in out
    assert "**passed**" not in out
    assert out.endswith(f"## {suite}\n\nskipped: it evaluates real models (LLM__FAKE=true)\n")


def test_experiment_metadata_records_app_models_and_collection_version() -> None:
    settings = Settings(_env_file=None, langsmith_api_key=SecretStr("ls-key"))

    experiment = cli._experiment(settings, "generation", "full", collection_version=2)

    assert experiment is not None
    assert experiment.metadata["collection_version"] == 2
    app_models = experiment.metadata["app_models"]
    assert isinstance(app_models, dict)
    assert {"router-fast", "agent-default"} <= app_models.keys()
