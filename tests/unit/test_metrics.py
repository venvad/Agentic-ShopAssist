"""EMF metric lines, and the LiteLLM callback that writes the LLM metrics (spec §12)."""

import json
from typing import Any

import pytest
from pydantic import SecretStr

from shopassist.config import Settings
from shopassist.llm.gateway import create_gateway, llm_metrics_callback
from shopassist.observability.metrics import NAMESPACE, emit

PRIMARY_OF = {"agent-default-claude": "agent-default", "router-fast-claude": "router-fast"}


def emitted(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    lines = capsys.readouterr().out.splitlines()
    return [record for line in lines if "_aws" in (record := json.loads(line))]


def test_emit_writes_one_cloudwatch_emf_line(capsys: pytest.CaptureFixture[str]) -> None:
    emit("turn.outcome", 1, "Count", outcome="answered")

    (record,) = emitted(capsys)
    assert record["turn.outcome"] == 1
    assert record["outcome"] == "answered"
    (directive,) = record["_aws"]["CloudWatchMetrics"]
    assert directive == {
        "Namespace": NAMESPACE,
        "Dimensions": [["outcome"]],
        "Metrics": [{"Name": "turn.outcome", "Unit": "Count"}],
    }
    assert isinstance(record["_aws"]["Timestamp"], int)


def test_a_metric_without_dimensions_has_one_empty_dimension_set(
    capsys: pytest.CaptureFixture[str],
) -> None:
    emit("turn.duration_ms", 12.5, "Milliseconds")

    (record,) = emitted(capsys)
    assert record["_aws"]["CloudWatchMetrics"][0]["Dimensions"] == [[]]


async def test_a_call_served_by_its_own_group_records_cost_and_no_fallback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    record = llm_metrics_callback(PRIMARY_OF)
    payload = {"model_group": "agent-default", "response_cost": 0.0002}

    await record({"standard_logging_object": payload}, None, None, None)

    cost, fallback = emitted(capsys)
    assert cost["llm.cost_usd"] == 0.0002
    assert (fallback["llm.fallback"], fallback["model_group"]) == (0.0, "agent-default")


async def test_a_call_served_by_a_fallback_counts_against_the_group_it_started_in(
    capsys: pytest.CaptureFixture[str],
) -> None:
    record = llm_metrics_callback(PRIMARY_OF)
    payload = {"model_group": "router-fast-claude", "response_cost": None}

    await record({"standard_logging_object": payload}, None, None, None)

    (fallback,) = emitted(capsys)  # no cost line: litellm couldn't price the call
    assert (fallback["llm.fallback"], fallback["model_group"]) == (1.0, "router-fast")


def test_building_the_gateway_registers_one_metrics_callback() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key=SecretStr("sk-openai-test"),
        anthropic_api_key=SecretStr("sk-ant-test"),
    )

    create_gateway(settings)
    create_gateway(settings)

    import litellm  # after create_gateway, which sets litellm's import options

    assert len(litellm.success_callback) == 1
    create_gateway(settings, metrics=False)
    assert litellm.success_callback == []
