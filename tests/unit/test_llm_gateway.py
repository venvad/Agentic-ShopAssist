from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
import yaml
from langchain_core.messages import HumanMessage
from pydantic import SecretStr

from shopassist.config import LLMSettings, Settings
from shopassist.domain.errors import LLMUnavailableError
from shopassist.llm.gateway import (
    MODEL_GROUPS,
    OFFLINE_ANSWER,
    call_model,
    create_gateway,
    offline_gateway,
)
from tests.fakes.llm import ScriptedChatModel

SETTINGS = Settings(
    _env_file=None,
    openai_api_key=SecretStr("sk-openai-test"),
    anthropic_api_key=SecretStr("sk-ant-test"),
)


def _shipped_router_settings() -> dict[str, Any]:
    config = yaml.safe_load(Path(SETTINGS.llm.router_config).read_text("utf-8"))
    settings: dict[str, Any] = config["router_settings"]
    return settings


def _deployments() -> list[dict[str, Any]]:
    router = create_gateway(SETTINGS, metrics=False)["agent-default"].router
    return list(router.registry().all())


def test_one_model_per_entry_group_sharing_one_router() -> None:
    gateway = create_gateway(SETTINGS, metrics=False)

    models = [gateway[group] for group in ("router-fast", "agent-default")]

    assert [m.model for m in models] == ["router-fast", "agent-default"]
    assert len({id(m.router) for m in models}) == 1


def test_each_deployment_gets_its_provider_key_from_settings() -> None:
    keys = {d["litellm_params"]["model"]: d["litellm_params"]["api_key"] for d in _deployments()}

    assert keys["openai/gpt-6-luna"] == "sk-openai-test"
    assert keys["anthropic/claude-haiku-5-5"] == "sk-ant-test"


def test_fallbacks_go_from_openai_to_claude_in_each_tier() -> None:
    router = create_gateway(SETTINGS, metrics=False)["agent-default"].router

    assert router.settings().fallbacks == [
        {"router-fast": ["router-fast-claude"]},
        {"agent-default": ["agent-default-claude"]},
    ]


def test_no_sampling_or_thinking_parameters_reach_claude() -> None:
    claude = [d["litellm_params"] for d in _deployments() if "claude" in d["model_name"]]

    assert len(claude) == 2
    assert all(not {"temperature", "thinking", "reasoning_effort"} & p.keys() for p in claude)
    gateway = create_gateway(SETTINGS, metrics=False)
    assert gateway["agent-default"]._default_params["temperature"] is None


def test_claude_deployments_cache_the_system_prompt() -> None:
    claude = [d["litellm_params"] for d in _deployments() if "claude" in d["model_name"]]

    assert {str(p.get("cache_control_injection_points")) for p in claude} == {
        "[{'location': 'message', 'role': 'system'}]"
    }


def test_create_gateway_rejects_fake_mode() -> None:
    with pytest.raises(ValueError, match="offline_gateway"):
        create_gateway(Settings(_env_file=None, llm=LLMSettings(fake=True)))


async def test_offline_models_answer_every_group_with_the_offline_notice() -> None:
    gateway = offline_gateway()

    for group in MODEL_GROUPS:
        model = gateway[group].bind_tools([], tool_choice="auto")
        reply = await call_model(model, [HumanMessage("Any earbuds?")])
        assert reply.text == OFFLINE_ANSWER
        assert reply.tool_calls == []


async def test_router_failure_after_fallbacks_is_llm_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")  # no price list download
    monkeypatch.setenv("LITELLM_MODE", "PRODUCTION")  # don't load .env into os.environ
    from langchain_litellm import ChatLiteLLMRouter
    from litellm.router import Router

    # mock_response makes litellm fail as the provider would, without a network call.
    failing = {"api_key": "sk-test", "mock_response": "litellm.InternalServerError"}
    router = Router(
        model_list=[
            {"model_name": "primary", "litellm_params": {"model": "openai/gpt-6-luna", **failing}},
            {
                "model_name": "fallback",
                "litellm_params": {"model": "anthropic/claude-haiku-5-5", **failing},
            },
        ],
        fallbacks=[{"primary": ["fallback"]}],
        num_retries=0,
        allowed_fails=0,
        cooldown_time=30,
    )
    model = ChatLiteLLMRouter(router=router, model="primary")

    with pytest.raises(LLMUnavailableError) as first:
        await call_model(model, [HumanMessage("hi")])
    assert isinstance(first.value.__cause__, openai.OpenAIError)
    # Both deployments are now in circuit-breaker cooldown (raises RouterRateLimitError).
    with pytest.raises(LLMUnavailableError) as second:
        await call_model(model, [HumanMessage("hi again")])
    assert type(second.value.__cause__).__name__ == "RouterRateLimitError"


async def test_a_timed_out_call_goes_to_the_fallback_without_a_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")  # no price list download
    monkeypatch.setenv("LITELLM_MODE", "PRODUCTION")  # don't load .env into os.environ
    import litellm
    from litellm.router import Router

    # The shipped retry and fallback settings, on deployments that never reach a provider.
    shipped = _shipped_router_settings()
    slow = {"model": "openai/gpt-6-luna", "api_key": "sk-test", "timeout": 0.05}
    answers = {"model": "anthropic/claude-haiku-5-5", "api_key": "sk-test", "mock_response": "hi"}
    router = Router(
        model_list=[
            {"model_name": "agent-default", "litellm_params": {**slow, "mock_timeout": True}},
            {"model_name": "agent-default-claude", "litellm_params": answers},
        ],
        **shipped,
    )
    attempts: list[str] = []
    complete = litellm.acompletion

    async def counting(*args: Any, **kwargs: Any) -> Any:
        attempts.append(kwargs["model"])
        return await complete(*args, **kwargs)

    monkeypatch.setattr(litellm, "acompletion", counting)

    reply = await router.acompletion(
        model="agent-default", messages=[{"role": "user", "content": "hi"}]
    )

    assert reply.choices[0].message.content == "hi"
    assert attempts == ["openai/gpt-6-luna", "anthropic/claude-haiku-5-5"]


async def test_bad_request_error_is_not_masked_as_llm_unavailable() -> None:
    response = httpx.Response(400, request=httpx.Request("POST", "https://llm.invalid"))
    bad_request = openai.BadRequestError("invalid tool schema", response=response, body=None)
    model = ScriptedChatModel(replies=[bad_request])

    with pytest.raises(openai.BadRequestError):
        await call_model(model, [HumanMessage("hi")])


async def test_content_policy_violation_returns_content_filter_reply() -> None:
    class ContentPolicyViolationError(openai.BadRequestError):
        pass

    response = httpx.Response(400, request=httpx.Request("POST", "https://llm.invalid"))
    blocked = ContentPolicyViolationError("blocked by safety policy", response=response, body=None)
    model = ScriptedChatModel(replies=[blocked])

    reply = await call_model(model, [HumanMessage("unsafe")])

    assert reply.response_metadata["finish_reason"] == "content_filter"
