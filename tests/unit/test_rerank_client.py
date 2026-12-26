"""Rerank 客户端边界合同:超时受配置约束,认证失败明确分类。"""

from __future__ import annotations

from typing import Any

import aiohttp
import pytest

from aimlab.sag.config import RerankConfig
from aimlab.sag.core.ai.rerank import RerankClient
from aimlab.sag.exceptions import AIAuthError, AIError, AIInvalidRequestError, AITransientError


class _FakeResponse:
    def __init__(self, status: int, payload: dict[str, Any] | None = None) -> None:
        self.status = status
        self._payload = payload or {}
        self.text_called = False

    async def json(self) -> dict[str, Any]:
        return self._payload

    async def text(self) -> str:
        self.text_called = True
        return "provider-error-body"

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakeSession:
    captured_kwargs: list[dict[str, Any]] = []
    outcome: object = None

    def __init__(self, **kwargs: Any) -> None:
        _FakeSession.captured_kwargs.append(kwargs)

    async def __aenter__(self) -> _FakeSession:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def post(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        if isinstance(_FakeSession.outcome, Exception):
            raise _FakeSession.outcome
        return _FakeSession.outcome


@pytest.fixture(autouse=True)
def fake_session(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeSession.captured_kwargs = []
    _FakeSession.outcome = None
    monkeypatch.setattr(aiohttp, "ClientSession", _FakeSession)


def _client(timeout: int = 7) -> RerankClient:
    return RerankClient(
        model="rerank-model",
        base_url="https://rerank.test/v1",
        api_key="secret",
        timeout=timeout,
    )


def test_rerank_config_carries_bounded_timeout() -> None:
    assert RerankConfig(model="m").timeout == 30
    with pytest.raises(ValueError):
        RerankConfig(model="m", timeout=0)


async def test_rerank_applies_configured_timeout_to_the_http_session() -> None:
    _FakeSession.outcome = _FakeResponse(
        200,
        {"results": [{"index": 0, "relevance_score": 0.9}]},
    )

    results = await _client(timeout=7).rerank("query", [{"id": "a", "text": "doc"}])

    assert results == [{"index": 0, "id": "a", "score": 0.9}]
    timeout = _FakeSession.captured_kwargs[0]["timeout"]
    assert isinstance(timeout, aiohttp.ClientTimeout)
    assert timeout.total == 7


async def test_rerank_maps_rejected_credential_to_auth_error() -> None:
    response = _FakeResponse(401)
    _FakeSession.outcome = response

    with pytest.raises(AIAuthError):
        await _client().rerank("query", [{"id": "a", "text": "doc"}])

    assert response.text_called is False


@pytest.mark.parametrize(
    ("status", "expected_type", "retryable"),
    [
        (400, AIInvalidRequestError, False),
        (403, AIAuthError, False),
        (429, AITransientError, True),
        (503, AITransientError, True),
    ],
)
async def test_rerank_uses_shared_status_policy_without_reading_provider_body(
    status: int,
    expected_type: type[AIError],
    retryable: bool,
) -> None:
    response = _FakeResponse(status)
    _FakeSession.outcome = response

    with pytest.raises(expected_type) as caught:
        await _client().rerank("query", [{"id": "a", "text": "doc"}])

    assert caught.value.retryable is retryable
    assert caught.value.details["status_code"] == status
    assert response.text_called is False


async def test_rerank_maps_timeout_to_bounded_ai_error() -> None:
    _FakeSession.outcome = TimeoutError()

    with pytest.raises(AITransientError, match="超时") as caught:
        await _client(timeout=7).rerank("query", [{"id": "a", "text": "doc"}])

    assert caught.value.retryable is True
