"""启动前模型探测的合同:凭证错误立即失败,成功不留连接。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from aimlab.sag.config import EmbeddingConfig, EngineConfig, LLMConfig
from aimlab.sag.exceptions import AIAuthError, AIError
from aimlab.sag.preflight import verify_model_access


class FakeEmbeddings:
    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class FakeOpenAI:
    outcome: object = None
    instances: list[FakeOpenAI] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.base_url = httpx.URL(kwargs.get("base_url") or "https://api.openai.com/v1")
        self.embeddings = FakeEmbeddings(self.outcome)
        self.closed = False
        FakeOpenAI.instances.append(self)

    async def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def fake_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeOpenAI.outcome = None
    FakeOpenAI.instances = []
    monkeypatch.setattr(openai, "AsyncOpenAI", FakeOpenAI)


def _config() -> EngineConfig:
    return EngineConfig(
        storage_mode="lite",
        llm=LLMConfig(api_key="llm-secret", model="llm-model"),
        embedding=EmbeddingConfig(
            model="embedding-model",
            schema_dimensions=2,
            request_dimensions=2,
            base_url="https://embedding.internal/v1",
            timeout=60,
        ),
    )


def _vector_response() -> object:
    return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0, 2.0])])


async def test_probe_sends_one_minimal_request_and_closes_pool() -> None:
    FakeOpenAI.outcome = _vector_response()

    await verify_model_access(_config())

    sdk = FakeOpenAI.instances[0]
    # 凭证回退到 LLM 的 api_key;探测不留长连接
    assert sdk.kwargs["api_key"] == "llm-secret"
    assert sdk.kwargs["timeout"] == 30
    assert sdk.closed is True
    assert len(sdk.embeddings.calls) == 1
    assert sdk.embeddings.calls[0]["dimensions"] == 2


async def test_probe_raises_auth_error_for_rejected_credential() -> None:
    response = httpx.Response(
        401,
        request=httpx.Request("POST", "https://embedding.internal/v1/embeddings"),
    )
    FakeOpenAI.outcome = openai.AuthenticationError("Unauthorized", response=response, body=None)

    with pytest.raises(AIAuthError):
        await verify_model_access(_config())

    assert FakeOpenAI.instances[0].closed is True


async def test_probe_raises_ai_error_for_wrong_dimensions() -> None:
    FakeOpenAI.outcome = SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0])])

    with pytest.raises(AIError, match="维度"):
        await verify_model_access(_config())


async def test_probe_uses_schema_dimension_without_sending_dimensions() -> None:
    config = _config()
    config.embedding = EmbeddingConfig(model="fixed", schema_dimensions=2, request_dimensions=None)
    FakeOpenAI.outcome = _vector_response()
    await verify_model_access(config)
    assert "dimensions" not in FakeOpenAI.instances[-1].embeddings.calls[0]
    assert FakeOpenAI.instances[-1].closed
    FakeOpenAI.outcome = SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0])])
    with pytest.raises(AIError, match="维度"):
        await verify_model_access(config)
    assert FakeOpenAI.instances[-1].closed
