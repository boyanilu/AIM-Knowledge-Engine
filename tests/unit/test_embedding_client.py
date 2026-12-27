"""Embedding provider boundary contracts."""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from typing import Any

import openai
import pytest

from aimlab.sag.core.ai import factory
from aimlab.sag.core.ai.embedding import EmbeddingClient
from aimlab.sag.exceptions import AIAuthError, AIError, AITransientError, ConfigError
from aimlab.sag.modules.load.processor import DocumentProcessor
from aimlab.sag.utils.batch import EmbeddingBatchProcessor


class FakeEmbeddings:
    def __init__(self, responses: list[object]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        outcome = self.responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeOpenAI:
    responses: list[object] = []
    instances: list[FakeOpenAI] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.base_url = (
            kwargs.get("base_url")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/") + "/"
        self.embeddings = FakeEmbeddings(self.responses.copy())
        self.closed = False
        self.instances.append(self)

    async def close(self) -> None:
        self.closed = True


def _response(*items: tuple[int, list[float]]) -> object:
    return SimpleNamespace(
        data=[SimpleNamespace(index=index, embedding=embedding) for index, embedding in items]
    )


@pytest.fixture(autouse=True)
def fake_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeOpenAI.responses = []
    FakeOpenAI.instances = []
    monkeypatch.setattr(openai, "AsyncOpenAI", FakeOpenAI)


async def test_embedding_client_applies_limits_orders_batch_and_closes_pool() -> None:
    FakeOpenAI.responses = [_response((1, [3.0, 4.0]), (0, [1.0, 2.0]))]
    client = EmbeddingClient(
        model="embedding-model",
        base_url="https://embedding.internal/v1",
        api_key="secret",
        schema_dimensions=2,
        request_dimensions=2,
        max_tokens=32,
        timeout=7,
        max_retries=1,
    )
    sdk = FakeOpenAI.instances[0]

    assert sdk.kwargs == {
        "api_key": "secret",
        "base_url": "https://embedding.internal/v1",
        "timeout": 7,
        "max_retries": 0,
    }
    assert client.max_retries == 1
    assert await client.batch_generate(["first", "second"]) == [[1.0, 2.0], [3.0, 4.0]]
    assert sdk.embeddings.calls == [
        {
            "input": ["first", "second"],
            "model": "embedding-model",
            "dimensions": 2,
        }
    ]
    assert await client.batch_generate([]) == []
    assert len(sdk.embeddings.calls) == 1

    await client.close()
    assert sdk.closed is True


async def test_embedding_retry_is_owned_by_sag(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Unavailable(Exception):
        status_code = 503

    async def no_sleep(delay: float) -> None:
        assert delay == 0.5

    FakeOpenAI.responses = [_Unavailable("provider body"), _response((0, [1.0, 2.0]))]
    monkeypatch.setattr("aimlab.sag.core.ai.embedding.asyncio.sleep", no_sleep)
    client = EmbeddingClient(
        model="embedding-model",
        api_key="secret",
        schema_dimensions=2,
        request_dimensions=2,
        max_retries=1,
    )
    sdk = FakeOpenAI.instances[0]

    assert await client.generate("text") == [1.0, 2.0]
    assert len(sdk.embeddings.calls) == 2
    assert sdk.kwargs["max_retries"] == 0


async def test_embedding_auth_failure_never_retries() -> None:
    class _Unauthorized(Exception):
        status_code = 401

    FakeOpenAI.responses = [_Unauthorized("secret provider body")]
    client = EmbeddingClient(
        model="embedding-model",
        api_key="secret",
        schema_dimensions=2,
        request_dimensions=2,
        max_retries=3,
    )
    sdk = FakeOpenAI.instances[0]

    with pytest.raises(AIAuthError):
        await client.generate("text")

    assert len(sdk.embeddings.calls) == 1


async def test_embedding_batch_auth_failure_does_not_fan_out_per_item() -> None:
    class _AuthFailingClient:
        batch_calls = 0
        item_calls = 0

        async def batch_generate(self, texts: list[str]) -> list[list[float]]:
            self.batch_calls += 1
            raise AIAuthError("认证失败")

        async def generate(self, text: str) -> list[float]:
            self.item_calls += 1
            raise AssertionError(f"unexpected per-item request: {text}")

    client = _AuthFailingClient()
    processor = EmbeddingBatchProcessor(batch_size=3)

    with pytest.raises(AIAuthError):
        await processor.process(["a", "b", "c"], str, client)

    assert client.batch_calls == 1
    assert client.item_calls == 0


async def test_document_processor_preserves_normalized_retry_contract() -> None:
    failure = AITransientError("临时失败")

    class _FailingEmbedding:
        async def generate(self, text: str) -> list[float]:
            raise failure

    processor = DocumentProcessor(_FailingEmbedding())

    with pytest.raises(AITransientError) as caught:
        await processor.generate_embedding("text")

    assert caught.value is failure
    assert caught.value.retryable is True


@pytest.mark.parametrize(
    "response, message",
    [
        (_response((0, [1.0, 2.0])), "返回数量错误"),
        (_response((0, [1.0, 2.0]), (0, [3.0, 4.0])), "结果索引"),
        (_response((0, [1.0]), (1, [2.0])), "返回维度错误"),
    ],
)
async def test_embedding_client_rejects_malformed_provider_batches(
    response: object,
    message: str,
) -> None:
    FakeOpenAI.responses = [response]
    client = EmbeddingClient(
        model="embedding-model",
        api_key="secret",
        schema_dimensions=2,
        request_dimensions=2,
        max_tokens=32,
    )

    with pytest.raises(AIError, match=message):
        await client.batch_generate(["first", "second"])


async def test_embedding_unknown_error_keeps_raw_text_for_diagnosis(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-secret-provider-response-user-content"
    client = EmbeddingClient(
        model="embedding-model", api_key="secret", schema_dimensions=2, request_dimensions=2
    )

    async def fail_create(**kwargs: Any) -> object:
        del kwargs
        raise RuntimeError(secret)

    client.client.embeddings.create = fail_create
    with caplog.at_level(logging.ERROR, logger="aimlab.sag.ai.embedding"):
        with pytest.raises(AIError) as exc_info:
            await client.generate("private document text")

    rendered_logs = "\n".join(
        str(getattr(record, "error_preview", "")) for record in caplog.records
    )
    # UNKNOWN 失败没有固定模板：公开错误与受控日志预览保留原文，否则无法排查。
    assert secret in str(exc_info.value)
    assert "provider_error" not in exc_info.value.details
    assert secret in rendered_logs


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_dimensions", 0),
        ("request_dimensions", True),
        ("max_tokens", 0),
        ("timeout", "60"),
        ("max_retries", -1),
    ],
)
async def test_embedding_factory_rejects_invalid_numeric_configuration(
    field: str,
    value: object,
) -> None:
    config: dict[str, object] = {
        "model": "embedding-model",
        "api_key": "secret",
        "schema_dimensions": 2,
        "max_tokens": 32,
        "timeout": 7,
        "max_retries": 1,
    }
    config[field] = value

    with pytest.raises(ConfigError, match=field):
        await factory.create_embedding_client(embedding_config=config)


@pytest.mark.parametrize("via_factory", [False, True])
@pytest.mark.parametrize("batch", [False, True])
async def test_schema_dimension_is_checked_without_request_parameter(via_factory, batch) -> None:
    FakeOpenAI.responses = [_response((0, [1.0] * 1024)), _response((0, [1.0] * 512))]
    config = {
        "model": "BAAI/bge-m3",
        "api_key": "secret",
        "schema_dimensions": 1024,
        "request_dimensions": None,
    }
    client = (
        await factory.create_embedding_client(embedding_config=config)
        if via_factory
        else EmbeddingClient(**config)
    )
    try:
        if batch:
            assert len((await client.batch_generate(["test"]))[0]) == 1024
        else:
            assert len(await client.generate("test")) == 1024
        with pytest.raises(AIError, match="维度"):
            if batch:
                await client.batch_generate(["test"])
            else:
                await client.generate("test")
        assert all("dimensions" not in call for call in FakeOpenAI.instances[-1].embeddings.calls)
    finally:
        await client.close()


@pytest.mark.parametrize(
    ("options", "expected_request"),
    [
        ({"schema_dimensions": 2, "request_dimensions": 2}, 2),
        ({"schema_dimensions": 2}, None),
        ({"schema_dimensions": 2, "request_dimensions": 3}, 3),
        ({"request_dimensions": 2}, 2),
    ],
)
async def test_factory_dimension_resolution(options, expected_request) -> None:
    FakeOpenAI.responses = [_response((0, [1.0, 2.0]))]
    client = await factory.create_embedding_client(
        embedding_config={"model": "model", "api_key": "secret", **options}
    )
    try:
        assert await client.generate("test") == [1.0, 2.0]
        call = FakeOpenAI.instances[-1].embeddings.calls[0]
        if expected_request is None:
            assert "dimensions" not in call
        else:
            assert call["dimensions"] == expected_request
    finally:
        await client.close()


async def test_factory_rejects_removed_dimensions_option() -> None:
    with pytest.raises(ConfigError, match="dimensions 已移除"):
        await factory.create_embedding_client(
            embedding_config={"model": "model", "api_key": "secret", "dimensions": 2}
        )


async def test_adapter_preserves_explicit_null_request_dimension() -> None:
    from aimlab.sag.config import EmbeddingConfig
    from aimlab.sag.core.adapters.defaults import OpenAIEmbeddingAdapter

    FakeOpenAI.responses = [_response((0, [1.0, 2.0]))]
    adapter = OpenAIEmbeddingAdapter(
        config=EmbeddingConfig(
            model="fixed",
            api_key="secret",
            schema_dimensions=2,
            request_dimensions=None,
        )
    )
    try:
        assert await adapter.generate("test") == [1.0, 2.0]
        assert "dimensions" not in FakeOpenAI.instances[-1].embeddings.calls[0]
    finally:
        await adapter.close()


async def test_prepared_embedding_input_is_the_input_sent_by_single_and_batch(monkeypatch):
    import json

    from aimlab.sag.core.ai import embedding

    monkeypatch.setattr(embedding, "_token_encoding", lambda: None)
    FakeOpenAI.responses = [_response((0, [1.0, 2.0])), _response((0, [3.0, 4.0]))]
    client = EmbeddingClient(
        model="embedding-model",
        api_key="secret",
        base_url="https://embedding.internal/v1",
        max_tokens=10,
        schema_dimensions=2,
        request_dimensions=2,
    )
    try:
        prepared = client.prepare_input("a" * 40)
        assert prepared.wire_text == "a" * 9
        options = json.loads(prepared.model_identity.output_options_json)
        assert options["request_dimensions"] == 2
        assert options["schema_dimensions"] == 2
        assert options["max_tokens"] == 10
        assert "secret" not in repr(prepared.model_identity)
        assert await client.generate("a" * 40) == [1.0, 2.0]
        assert await client.batch_generate(["a" * 40]) == [[3.0, 4.0]]
        assert [call["input"] for call in client.client.embeddings.calls] == ["a" * 9, ["a" * 9]]
    finally:
        await client.close()


async def test_embedding_identity_tracks_endpoint_dimensions_and_tokenizer_not_secrets(monkeypatch):
    from aimlab.sag.core.ai import embedding

    monkeypatch.setattr(embedding, "_token_encoding", lambda: None)
    common = {
        "model": "model",
        "base_url": "https://embedding.internal/v1",
        "max_tokens": 20,
        "schema_dimensions": 2,
        "request_dimensions": None,
    }
    first = EmbeddingClient(**common, api_key="secret-one", timeout=5, max_retries=0)
    same = EmbeddingClient(**common, api_key="secret-two", timeout=60, max_retries=4)
    different = EmbeddingClient(**{**common, "request_dimensions": 2}, api_key="other")
    endpoint = EmbeddingClient(
        **{**common, "base_url": "https://other.internal/v1"}, api_key="other"
    )
    try:
        before = first.prepare_input("text")
        assert before.model_identity == same.prepare_input("text").model_identity
        assert before.model_identity != different.prepare_input("text").model_identity
        assert before.model_identity != endpoint.prepare_input("text").model_identity

        class Encoding:
            name = "different-tokenizer"

        monkeypatch.setattr(embedding, "_token_encoding", lambda: Encoding())
        assert before.model_identity != first.prepare_input("text").model_identity
    finally:
        for client in (first, same, different, endpoint):
            await client.close()


@pytest.mark.parametrize("batch", [False, True])
async def test_short_embedding_does_not_initialize_optional_reuse_tokenizer(monkeypatch, batch):
    from aimlab.sag.core.ai import embedding

    def unexpected_tokenizer():
        raise AssertionError("short embedding must not initialize the reuse tokenizer")

    monkeypatch.setattr(embedding, "_token_encoding", unexpected_tokenizer)
    FakeOpenAI.responses = [_response((0, [1.0]))]
    client = EmbeddingClient(model="model", api_key="k", schema_dimensions=1)
    try:
        if batch:
            assert await client.batch_generate(["short query"]) == [[1.0]]
        else:
            assert await client.generate("short query") == [1.0]
        assert client.client.embeddings.calls[0]["input"] == (
            ["short query"] if batch else "short query"
        )
    finally:
        await client.close()
