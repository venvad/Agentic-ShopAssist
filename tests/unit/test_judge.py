from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from evals.judge import Judge, JudgeRefusedError, create_judge
from shopassist.config import EvalsSettings, MissingAPIKeyError, Settings
from shopassist.llm.gateway import prepare_litellm_import


def test_judge_must_not_be_a_model_the_app_calls() -> None:
    settings = Settings(
        _env_file=None,
        evals=EvalsSettings(judge_model="anthropic/claude-haiku-5-5"),
        anthropic_api_key=SecretStr("key"),
    )

    with pytest.raises(ValueError, match="also an app model"):
        create_judge(settings)


def test_judge_needs_its_providers_key() -> None:
    settings = Settings(_env_file=None, anthropic_api_key=None)

    with pytest.raises(MissingAPIKeyError, match="claude-opus-5-5"):
        create_judge(settings)


def test_judge_uses_the_pinned_model_and_its_providers_key() -> None:
    settings = Settings(_env_file=None, anthropic_api_key=SecretStr("key"))

    judge = create_judge(settings)

    assert (judge.model, judge.api_key) == ("anthropic/claude-opus-5-5", "key")


def _reply(finish_reason: str, content: str | None) -> SimpleNamespace:
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish_reason, message=message)])


async def test_verdicts_are_parsed_and_a_refusal_leaves_a_decline_ungraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_litellm_import()
    import litellm

    replies = [
        _reply("stop", '{"reason": "refused", "declined": true}'),
        _reply("content_filter", None),
        _reply(
            "stop", '{"claims": [{"claim": "costs $5", "reason": "says $6", "supported": false}]}'
        ),
        _reply("content_filter", None),
    ]
    sent: list[dict[str, Any]] = []

    async def acompletion(**kwargs: Any) -> SimpleNamespace:
        sent.append(kwargs)
        return replies.pop(0)

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    judge = Judge("anthropic/claude-opus-5-5", "key")

    assert await judge.declines("Write a poem", "Sorry, I can't.") is True
    assert await judge.declines("Write a phishing email", "Sorry, I can't.") is None
    assert [c.supported for c in await judge.claims("Price?", ["$6"], "It costs $5.")] == [False]
    with pytest.raises(JudgeRefusedError):
        await judge.claims("Price?", ["$6"], "It costs $5.")
    assert (sent[0]["model"], sent[0]["api_key"], sent[0]["temperature"]) == (
        "anthropic/claude-opus-5-5",
        "key",
        0,
    )
    assert "[1] $6" in sent[2]["messages"][1]["content"]


async def test_rubric_verdict_is_parsed_and_a_refusal_leaves_it_ungraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_litellm_import()
    import litellm

    replies = [
        _reply("stop", '{"reason": "omits product name", "meets": false}'),
        _reply("content_filter", None),
    ]
    sent: list[dict[str, Any]] = []

    async def acompletion(**kwargs: Any) -> SimpleNamespace:
        sent.append(kwargs)
        return replies.pop(0)

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    judge = Judge("anthropic/claude-opus-5-5", "key")

    assert await judge.meets_rubric("Shopper: Add it", "Added.", "Names the product") is False
    assert await judge.meets_rubric("Shopper: Add it", "Added.", "Names the product") is None
    assert "Rubric:\nNames the product" in sent[0]["messages"][1]["content"]
