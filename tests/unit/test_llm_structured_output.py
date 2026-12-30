from __future__ import annotations

import json
from types import SimpleNamespace

import jsonschema
import pytest

from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
from aimlab.sag.core.ai.litellm_client import LiteLLMClient
from aimlab.sag.core.ai.models import LLMMessage, LLMProvider, LLMResponse, LLMRole, ModelConfig
from aimlab.sag.exceptions import LLMStructuredOutputError
from aimlab.sag.modules.extract.schema import (
    ExtractedEvent,
    FullExtractedEvent,
    extraction_response_schema,
)


def _model_config(
    *,
    max_retries: int = 5,
    structured_output_mode: str = "json_schema",
) -> ModelConfig:
    return ModelConfig(
        provider=LLMProvider.OPENAI,
        model="test",
        api_key="test",
        temperature=0,
        max_tokens=100,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
        max_retries=max_retries,
        structured_output_mode=structured_output_mode,
    )


class _CannedClient(BaseLLMClient):
    def __init__(self, content: str, *, structured_output_mode: str = "json_schema") -> None:
        super().__init__(_model_config(structured_output_mode=structured_output_mode))
        self.content = content
        self.calls = 0
        self.kwargs: dict = {}

    async def chat(self, messages, **kwargs):
        del messages
        self.calls += 1
        self.kwargs = kwargs
        return LLMResponse(content=self.content, model="test")

    async def chat_stream(self, messages, **kwargs):
        del messages, kwargs
        if False:  # pragma: no cover - satisfies the async generator contract
            yield "", None


async def test_schema_error_exposes_only_bounded_diagnostics() -> None:
    client = _CannedClient('{"index": 0, "secret_text": "must-not-leak"}')

    with pytest.raises(LLMStructuredOutputError) as caught:
        await client.chat_with_schema(
            [LLMMessage(role=LLMRole.USER, content="rank")],
            response_schema={
                "type": "object",
                "properties": {"results": {"type": "array"}},
                "required": ["results"],
                "additionalProperties": False,
            },
        )

    error = caught.value
    assert error.code == "schema_required"
    assert error.path == "$"
    assert error.expected == "required property"
    assert "secret_text" not in str(error)
    assert "must-not-leak" not in str(error)


async def test_retry_client_does_not_blind_retry_structured_content_error() -> None:
    inner = _CannedClient('{"index": 0}')
    client = LLMRetryClient(inner, max_retries=5)

    with pytest.raises(LLMStructuredOutputError):
        await client.chat_with_schema(
            [LLMMessage(role=LLMRole.USER, content="rank")],
            response_schema={
                "type": "object",
                "properties": {"results": {"type": "array"}},
                "required": ["results"],
                "additionalProperties": False,
            },
        )

    assert inner.calls == 1


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (
            "json_schema",
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": {"type": "object"},
                },
            },
        ),
        ("json_object", {"type": "json_object"}),
        ("prompt_only", None),
    ],
)
async def test_structured_output_modes_only_change_provider_request(mode, expected) -> None:
    client = _CannedClient("{}", structured_output_mode=mode)

    assert (
        await client.chat_with_schema(
            [LLMMessage(role=LLMRole.USER, content="Return JSON")],
            response_schema={"type": "object"},
        )
        == {}
    )

    assert client.kwargs.get("response_format") == expected


async def test_local_schema_validation_can_be_deferred_without_changing_provider_schema():
    client = _CannedClient('{"index": 0}')
    schema = {"type": "object", "properties": {"index": {"type": "integer", "minimum": 1}}}
    result = await client.chat_with_schema_once(
        [LLMMessage(role=LLMRole.USER, content="Return JSON")],
        response_schema=schema,
        validate_response_schema=False,
    )
    assert result == {"index": 0}
    assert client.kwargs["response_format"]["json_schema"]["schema"] == schema
    assert "validate_response_schema" not in client.kwargs
    with pytest.raises(LLMStructuredOutputError):
        await client.chat_with_schema_once(
            [LLMMessage(role=LLMRole.USER, content="Return JSON")],
            response_schema=schema,
        )


@pytest.mark.parametrize("payload", [{"email": "a@example.com"}, {"phone": "123"}])
async def test_public_schema_preserves_optional_one_of_fields(payload) -> None:
    schema = {
        "type": "object",
        "properties": {"email": {"type": "string"}, "phone": {"type": "string"}},
        "oneOf": [{"required": ["email"]}, {"required": ["phone"]}],
        "additionalProperties": False,
    }
    client = _CannedClient(json.dumps(payload))

    result = await client.chat_with_schema(
        [LLMMessage(role=LLMRole.USER, content="Return JSON")], response_schema=schema
    )

    provider_schema = client.kwargs["response_format"]["json_schema"]["schema"]
    jsonschema.validate(payload, provider_schema)
    assert provider_schema == schema
    assert result == payload


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("once", [False, True])
async def test_provider_schema_override_preserves_local_validation(retry, once) -> None:
    schema = {
        "type": "object",
        "properties": {"value": {"type": "string"}, "note": {"type": "string", "default": ""}},
        "required": ["value"],
    }
    provider_schema = {**schema, "required": ["value", "note"]}
    original_schema = json.loads(json.dumps(schema))
    original_provider_schema = json.loads(json.dumps(provider_schema))
    inner = _CannedClient('{"value": "ok"}')
    client = LLMRetryClient(inner) if retry else inner
    method = client.chat_with_schema_once if once else client.chat_with_schema

    result = await method(
        [LLMMessage(role=LLMRole.USER, content="Return JSON")],
        response_schema=schema,
        provider_response_schema=provider_schema,
        validate_response_schema=True,
    )

    assert result == {"value": "ok"}
    assert inner.kwargs["response_format"]["json_schema"]["schema"] == provider_schema
    assert "provider_response_schema" not in inner.kwargs
    assert "validate_response_schema" not in inner.kwargs
    assert schema == original_schema
    assert provider_schema == original_provider_schema


async def test_empty_provider_schema_override_does_not_use_local_schema() -> None:
    client = _CannedClient('{"value": "ok"}')

    result = await client.chat_with_schema(
        [LLMMessage(role=LLMRole.USER, content="Return JSON")],
        response_schema={"type": "object", "required": ["value"]},
        provider_response_schema={},
    )

    assert result == {"value": "ok"}
    assert "response_format" not in client.kwargs
    assert "provider_response_schema" not in client.kwargs


@pytest.mark.parametrize("method_name", ["chat_with_schema", "chat_with_schema_once"])
@pytest.mark.parametrize("retry", [False, True])
async def test_legacy_schema_overrides_do_not_inherit_provider_capability(
    monkeypatch, method_name, retry
) -> None:
    class LegacyClient(_CannedClient):
        pass

    async def legacy_schema(
        self,
        messages,
        response_schema=None,
        temperature=None,
        max_tokens=None,
        structured_output_mode=None,
    ):
        return await BaseLLMClient.chat_with_schema(
            self, messages, response_schema, temperature, max_tokens, structured_output_mode
        )

    monkeypatch.setattr(LegacyClient, method_name, legacy_schema)
    inner = LegacyClient("{}")
    client = LLMRetryClient(inner) if retry else inner
    kwargs = {"provider_response_schema": {}} if client.supports_provider_response_schema else {}

    result = await getattr(client, method_name)(
        [LLMMessage(role=LLMRole.USER, content="Return JSON")],
        response_schema={"type": "object"},
        **kwargs,
    )

    assert result == {}
    assert client.supports_provider_response_schema is False


@pytest.mark.parametrize("mode", ["minimal", "rich"])
async def test_litellm_extraction_request_requires_all_event_fields(monkeypatch, mode) -> None:
    event = {
        "title": "Acme 融资",
        "content": "Acme 完成融资。",
        "entities": [],
        "is_valid": True,
        "children": [],
    }
    if mode == "rich":
        event.update(reason="原文记载融资事实", summary="", references=[1])
    payload = {"type": "response", "data": {"items": [event]}}
    schema = extraction_response_schema(mode, input_item_count=1)
    provider_schema = extraction_response_schema(mode, input_item_count=1, for_provider=True)

    async def complete(**kwargs):
        assert "provider_response_schema" not in kwargs
        assert "validate_response_schema" not in kwargs
        assert kwargs["timeout"] == 2.25
        provider_schema = kwargs["response_format"]["json_schema"]["schema"]
        # 模拟服务端对实际请求的 strict required 检查，包括递归事件的 $defs。
        for name, definition in [("root", provider_schema), *provider_schema["$defs"].items()]:
            missing = set(definition["properties"]) - set(definition.get("required", []))
            assert not missing, (
                f"{name}: required must include every property; missing {sorted(missing)}"
            )
        jsonschema.validate(payload, provider_schema)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload)), finish_reason="stop"
                )
            ],
            model="test",
        )

    monkeypatch.setattr(
        "aimlab.sag.core.ai.litellm_client._load_litellm",
        lambda: SimpleNamespace(acompletion=complete),
    )
    client = LiteLLMClient(_model_config())
    result = await client.chat_with_schema(
        [LLMMessage(role=LLMRole.USER, content="Return JSON")],
        response_schema=schema,
        provider_response_schema=provider_schema,
        timeout=2.25,
    )
    assert result == payload


@pytest.mark.parametrize("mode", ["minimal", "rich"])
@pytest.mark.parametrize("output_mode", ["json_schema", "json_object", "prompt_only"])
async def test_provider_required_fields_preserve_local_extraction_defaults(
    mode, output_mode
) -> None:
    event = {"title": "Acme 融资", "content": "Acme 完成融资。"}
    if mode == "rich":
        event.update(reason="原文记载融资事实", references=[1])
    payload = {"type": "response", "data": {"items": [event]}}
    schema = extraction_response_schema(mode, input_item_count=1)
    provider_schema = extraction_response_schema(mode, input_item_count=1, for_provider=True)
    original_schema = json.loads(json.dumps(schema))
    client = _CannedClient(json.dumps(payload), structured_output_mode=output_mode)

    result = await client.chat_with_schema(
        [LLMMessage(role=LLMRole.USER, content="Return JSON")],
        response_schema=schema,
        provider_response_schema=provider_schema,
    )

    model = ExtractedEvent if mode == "minimal" else FullExtractedEvent
    parsed_event = model.model_validate(result["data"]["items"][0])
    assert parsed_event.children == ()
    assert parsed_event.entities == ()
    assert parsed_event.is_valid is True
    assert schema == original_schema
    assert "provider_response_schema" not in client.kwargs
    if output_mode == "json_object":
        assert client.kwargs["response_format"] == {"type": "json_object"}
    elif output_mode == "prompt_only":
        assert "response_format" not in client.kwargs
