"""Thinking mode is explicit and consistent across SAG LLM transports."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from aimlab.sag.core.ai.litellm_client import LiteLLMClient
from aimlab.sag.core.ai.llm import OpenAIClient
from aimlab.sag.core.ai.models import LLMMessage, LLMProvider, LLMRole, ModelConfig
from aimlab.sag.core.ai.request_options import chat_completion_request_options


def _config(*, model: str, enable_think: bool) -> ModelConfig:
    return ModelConfig(
        provider=LLMProvider.OPENAI,
        model=model,
        api_key="test",
        base_url="https://llm.example.com/v1",
        temperature=0.1,
        max_tokens=100,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
        enable_think=enable_think,
    )


def test_qwen_thinking_is_explicitly_disabled() -> None:
    assert chat_completion_request_options(
        model="openai/Qwen3.6-Flash",
        thinking_enabled=False,
    ) == {"extra_body": {"enable_thinking": False}}


def test_non_qwen_default_does_not_send_a_provider_extension() -> None:
    assert (
        chat_completion_request_options(
            model="openai/gpt-compatible-model",
            thinking_enabled=False,
        )
        == {}
    )


def test_explicit_thinking_is_forwarded_for_a_validated_gateway() -> None:
    assert chat_completion_request_options(
        model="another-hybrid-model",
        thinking_enabled=True,
    ) == {"extra_body": {"enable_thinking": True}}


def test_litellm_transport_includes_qwen_disable_switch() -> None:
    client = LiteLLMClient(_config(model="qwen3.6-flash", enable_think=False))

    request = client._common_kwargs(None, None)

    assert request["model"] == "openai/qwen3.6-flash"
    assert request["num_retries"] == 0
    assert request["extra_body"] == {"enable_thinking": False}


async def test_openai_transport_includes_qwen_disable_switch(
    monkeypatch: Any,
) -> None:
    client = OpenAIClient(_config(model="qwen3.6-flash", enable_think=False))
    captured: dict[str, Any] = {}

    async def complete(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return _Response()

    monkeypatch.setattr(client.client.chat.completions, "create", complete)

    await client.chat([LLMMessage(role=LLMRole.USER, content="hi")])

    assert captured["extra_body"] == {"enable_thinking": False}


async def test_litellm_respects_per_call_ranking_budget_without_changing_defaults(
    monkeypatch: Any,
) -> None:
    calls = []

    async def chunks():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=_Message())])

    async def complete(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return chunks() if kwargs.get("stream") else _Response()

    monkeypatch.setattr(
        "aimlab.sag.core.ai.litellm_client._load_litellm",
        lambda: SimpleNamespace(acompletion=complete),
    )
    client = LiteLLMClient(_config(model="qwen3.6-flash", enable_think=False))
    messages = [LLMMessage(role=LLMRole.USER, content="hi")]
    assert (await client.chat(messages, timeout=0.75)).content == "ok"
    assert [item async for item in client.chat_stream(messages, timeout=1.25)] == [("ok", None)]
    await client.chat(messages)
    assert [call["timeout"] for call in calls] == [0.75, 1.25, client.config.timeout]
    assert all(call["num_retries"] == 0 for call in calls)


class _Message:
    content = "ok"
    reasoning_content = None


class _Choice:
    message = _Message()
    finish_reason = "stop"


class _Usage:
    prompt_tokens = 1
    completion_tokens = 1
    total_tokens = 2


class _Response:
    choices = [_Choice()]
    usage = _Usage()
    model = "qwen3.6-flash"
