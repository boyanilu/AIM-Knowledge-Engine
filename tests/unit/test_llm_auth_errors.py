"""LLM provider failures keep bounded semantics and emit original diagnostics."""

from __future__ import annotations

from typing import Any

import httpx
import openai
import pytest

from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
from aimlab.sag.core.ai.embedding import EmbeddingClient
from aimlab.sag.core.ai.llm import OpenAIClient
from aimlab.sag.core.ai.models import LLMMessage, LLMProvider, LLMRole, ModelConfig
from aimlab.sag.core.ai.request_errors import translate_llm_provider_error
from aimlab.sag.exceptions import (
    AIAuthError,
    AIError,
    LLMAuthError,
    LLMConfigurationError,
    LLMContentPolicyError,
    LLMContextLengthError,
    LLMError,
    LLMInvalidRequestError,
    LLMRateLimitError,
    LLMRetryExhaustedError,
    LLMTransientError,
)
from aimlab.sag.utils import get_logger

_LITELLM_LOGGER = get_logger("ai.litellm")


def _translate_litellm(error: Exception, *, label: str) -> LLMError:
    return translate_llm_provider_error(
        error,
        label=label,
        provider="litellm",
        logger=_LITELLM_LOGGER,
    )


def _model_config(*, max_retries: int = 5) -> ModelConfig:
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
    )


def _openai_status_error(
    kind: type[openai.APIStatusError],
    status_code: int,
    *,
    body: object = None,
) -> openai.APIStatusError:
    response = httpx.Response(
        status_code,
        request=httpx.Request("POST", "https://llm.test/v1/chat/completions"),
    )
    return kind("provider rejected the call", response=response, body=body)


class _FailingClient(BaseLLMClient):
    def __init__(self, error: Exception) -> None:
        super().__init__(_model_config())
        self.error = error
        self.calls = 0

    async def chat(self, messages: Any, **kwargs: Any) -> Any:
        del messages, kwargs
        self.calls += 1
        raise self.error

    async def chat_stream(self, messages: Any, **kwargs: Any) -> Any:
        del messages, kwargs
        if False:  # pragma: no cover - satisfies the async generator contract
            yield "", None


async def test_retry_client_fails_fast_on_auth_error() -> None:
    inner = _FailingClient(LLMAuthError("认证失败"))
    client = LLMRetryClient(inner, max_retries=5, retry_delay=0)

    with pytest.raises(LLMAuthError):
        await client.chat([LLMMessage(role=LLMRole.USER, content="hi")])

    assert inner.calls == 1


async def test_retry_client_fails_fast_on_invalid_request() -> None:
    """错误模型名/无效参数重试不会变对；曾导致 404 携带退避被重试 5 次。"""

    inner = _FailingClient(LLMInvalidRequestError("模型不存在"))
    client = LLMRetryClient(inner, max_retries=5, retry_delay=0)

    with pytest.raises(LLMInvalidRequestError):
        await client.chat([LLMMessage(role=LLMRole.USER, content="hi")])

    assert inner.calls == 1


async def test_retry_client_still_retries_generic_llm_error() -> None:
    inner = _FailingClient(LLMTransientError("暂时失败"))
    client = LLMRetryClient(inner, max_retries=2, retry_delay=0)

    with pytest.raises(LLMError):
        await client.chat([LLMMessage(role=LLMRole.USER, content="hi")])

    assert inner.calls == 3


async def test_retry_client_does_not_retry_unknown_llm_error() -> None:
    inner = _FailingClient(LLMError("未知失败"))
    client = LLMRetryClient(inner, max_retries=2, retry_delay=0)

    with pytest.raises(LLMError):
        await client.chat([LLMMessage(role=LLMRole.USER, content="hi")])

    assert inner.calls == 1


async def test_structured_retry_uses_same_transient_contract() -> None:
    inner = _FailingClient(LLMTransientError("暂时失败"))
    client = LLMRetryClient(inner, max_retries=1, retry_delay=0)

    with pytest.raises(LLMRetryExhaustedError) as caught:
        await client.chat_with_schema(
            [LLMMessage(role=LLMRole.USER, content="hi")],
            response_schema={"type": "object"},
        )

    assert caught.value.attempts == 2
    assert inner.calls == 2


async def test_openai_client_maps_authentication_to_auth_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OpenAIClient(_model_config())
    assert client.client.max_retries == 0

    async def fail_create(**kwargs: Any) -> Any:
        del kwargs
        raise _openai_status_error(openai.AuthenticationError, 401)

    monkeypatch.setattr(client.client.chat.completions, "create", fail_create)

    with pytest.raises(LLMAuthError):
        await client.chat([LLMMessage(role=LLMRole.USER, content="hi")])

    with pytest.raises(LLMAuthError):
        async for _ in client.chat_stream([LLMMessage(role=LLMRole.USER, content="hi")]):
            pass


def test_litellm_error_translation_covers_auth_and_rate_limit() -> None:
    auth = _translate_litellm(
        _openai_status_error(openai.AuthenticationError, 401),
        label="litellm调用失败",
    )
    assert isinstance(auth, LLMAuthError)

    forbidden = _translate_litellm(
        _openai_status_error(openai.PermissionDeniedError, 403),
        label="litellm调用失败",
    )
    assert isinstance(forbidden, LLMAuthError)

    rate_limited = _translate_litellm(
        _openai_status_error(openai.RateLimitError, 429),
        label="litellm调用失败",
    )
    assert isinstance(rate_limited, LLMRateLimitError)

    class _StatusOnly(Exception):
        status_code = 401

    by_status = _translate_litellm(_StatusOnly("raw provider error"), label="litellm调用失败")
    assert isinstance(by_status, LLMAuthError)

    unknown = _translate_litellm(RuntimeError("sk-secret-should-not-leak"), label="litellm调用失败")
    assert isinstance(unknown, LLMError)
    assert not isinstance(unknown, LLMAuthError)
    # UNKNOWN 无固定模板，保留原文以便排查；分类失败不该静默丢信息。
    assert "sk-secret-should-not-leak" in str(unknown)

    passthrough = LLMError("已分类")
    assert _translate_litellm(passthrough, label="litellm调用失败") is passthrough


def test_litellm_error_translation_covers_invalid_requests() -> None:
    """400/404/422 归入不可重试类；此前它们落进普通 LLMError 被退避重试 5 次。"""

    for kind, status in (
        (openai.BadRequestError, 400),
        (openai.NotFoundError, 404),
        (openai.UnprocessableEntityError, 422),
    ):
        translated = _translate_litellm(
            _openai_status_error(kind, status),
            label="litellm调用失败",
        )
        assert isinstance(translated, LLMInvalidRequestError), kind.__name__
        if status in {404, 422}:
            assert isinstance(translated, LLMConfigurationError), kind.__name__

    class _StatusOnly(Exception):
        status_code = 404

    by_status = _translate_litellm(_StatusOnly("raw provider error"), label="litellm调用失败")
    assert isinstance(by_status, LLMConfigurationError)


@pytest.mark.parametrize(
    ("body", "expected_type", "provider_message"),
    [
        (
            {"error": {"code": "data_inspection_failed", "message": "sensitive output"}},
            LLMContentPolicyError,
            "sensitive output",
        ),
        (
            {"error": {"code": "context_length_exceeded", "message": "too many tokens"}},
            LLMContextLengthError,
            "too many tokens",
        ),
        (
            {"error": {"code": "invalid_parameter", "message": "response_format unsupported"}},
            LLMConfigurationError,
            "response_format unsupported",
        ),
    ],
)
def test_litellm_error_translation_logs_original_request_error(
    caplog: pytest.LogCaptureFixture,
    body: object,
    expected_type: type[LLMInvalidRequestError],
    provider_message: str,
) -> None:
    error = _openai_status_error(openai.BadRequestError, 400, body=body)

    with caplog.at_level("ERROR", logger="aimlab.sag.ai.litellm"):
        translated = _translate_litellm(error, label="litellm调用失败")

    assert isinstance(translated, expected_type)
    assert provider_message not in str(translated)
    assert "provider_error" not in translated.details
    assert provider_message in caplog.text
    assert caplog.records[-1].provider_error_code in {
        "data_inspection_failed",
        "context_length_exceeded",
        "invalid_parameter",
    }


def test_litellm_error_translation_summarizes_undecoded_binary_body(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """网关忽略 Accept-Encoding 时会回传未解压字节；整页乱码会淹没真正的错误。"""

    garbage = "\x1f\x8b\x08" + "".join(chr(index % 32) for index in range(4096))
    error = _openai_status_error(openai.BadRequestError, 400, body={"raw": garbage})

    with caplog.at_level("ERROR", logger="aimlab.sag.ai.litellm"):
        translated = _translate_litellm(error, label="litellm调用失败")

    assert garbage not in str(translated)
    assert "provider_error" not in translated.details
    assert "非文本响应体" in caplog.text
    assert len(str(translated)) < 1024


async def test_openai_client_maps_invalid_request_to_invalid_request_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OpenAIClient(_model_config())

    async def fail_create(**kwargs: Any) -> Any:
        del kwargs
        raise _openai_status_error(openai.NotFoundError, 404)

    monkeypatch.setattr(client.client.chat.completions, "create", fail_create)

    with pytest.raises(LLMInvalidRequestError):
        await client.chat([LLMMessage(role=LLMRole.USER, content="hi")])

    with pytest.raises(LLMInvalidRequestError):
        async for _ in client.chat_stream([LLMMessage(role=LLMRole.USER, content="hi")]):
            pass


async def test_openai_client_uses_shared_request_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OpenAIClient(_model_config())

    async def fail_create(**kwargs: Any) -> Any:
        del kwargs
        raise _openai_status_error(
            openai.BadRequestError,
            400,
            body={"error": {"code": "data_inspection_failed"}},
        )

    monkeypatch.setattr(client.client.chat.completions, "create", fail_create)

    with pytest.raises(LLMContentPolicyError):
        await client.chat([LLMMessage(role=LLMRole.USER, content="hi")])


async def test_embedding_client_maps_authentication_to_ai_auth_error() -> None:
    client = EmbeddingClient(
        model="embedding-model", api_key="secret", schema_dimensions=2, request_dimensions=2
    )
    calls = 0

    async def fail_create(**kwargs: Any) -> Any:
        nonlocal calls
        del kwargs
        calls += 1
        raise _openai_status_error(openai.AuthenticationError, 401)

    client.client.embeddings.create = fail_create

    with pytest.raises(AIAuthError):
        await client.generate("text")
    with pytest.raises(AIAuthError):
        await client.batch_generate(["text"])

    assert calls == 2
    assert issubclass(AIAuthError, AIError)
