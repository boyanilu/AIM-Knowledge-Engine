"""Jev 客户端边界合同:重试策略、answers 校验、分数合法性、超时受配置约束。"""

from __future__ import annotations

from typing import Any

import aiohttp
import pytest

from aimlab.sag.config import JevConfig
from aimlab.sag.core.ai.jev import JevClient
from aimlab.sag.exceptions import (
    AIAuthError,
    AIError,
    AIInvalidRequestError,
    AITransientError,
)


class _FakeResponse:
    def __init__(
        self,
        status: int,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self._payload = payload or {}
        self.headers = headers or {}

    async def json(self, content_type: str | None = None) -> dict[str, Any]:
        del content_type
        return self._payload

    async def text(self) -> str:
        return "provider-error-body"

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakeSession:
    captured_kwargs: list[dict[str, Any]] = []
    captured_posts: list[dict[str, Any]] = []
    outcomes: list[object] = []

    def __init__(self, **kwargs: Any) -> None:
        _FakeSession.captured_kwargs.append(kwargs)

    async def __aenter__(self) -> _FakeSession:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def post(self, *args: Any, **kwargs: Any) -> Any:
        _FakeSession.captured_posts.append({"args": args, "kwargs": kwargs})
        outcome = _FakeSession.outcomes.pop(0) if _FakeSession.outcomes else None
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _ok_payload(scores: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": "jev-test",
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "answers": scores,
    }


@pytest.fixture(autouse=True)
def fake_session(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeSession.captured_kwargs = []
    _FakeSession.captured_posts = []
    _FakeSession.outcomes = []
    monkeypatch.setattr(aiohttp, "ClientSession", _FakeSession)


def _client(timeout: float = 7.0, max_retries: int = 1) -> JevClient:
    return JevClient(
        model="jev-model",
        endpoint="https://jev.test/score",
        api_key="secret",
        timeout=timeout,
        max_retries=max_retries,
    )


def test_jev_config_defaults_and_bounds() -> None:
    config = JevConfig(model="m", api_key="k", endpoint="https://jev.test")
    assert config.max_content_len == 2000
    assert config.max_retries == 1
    with pytest.raises(ValueError):
        JevConfig(model="m", api_key="k", endpoint="https://jev.test", timeout=0.5)


async def test_score_posts_document_ids_and_returns_sorted_scores() -> None:
    _FakeSession.outcomes = [_FakeResponse(200, _ok_payload({"0": 0.3, "1": 0.9, "2": 0.6}))]

    ranked = await _client().score(
        "query",
        [{"id": "0", "text": "a"}, {"id": "1", "text": "b"}, {"id": "2", "text": "c"}],
        top_k=2,
        threshold=0.0,
    )

    assert ranked == [
        {"id": "1", "score": 0.9},
        {"id": "2", "score": 0.6},
    ]
    body = _FakeSession.captured_posts[0]["kwargs"]["data"]
    # questions 键 = 文档 id 原样回显(局内序号是调用方 _jev_rank 的职责)
    assert b'"0"' in body and b'"1"' in body and b'"2"' in body
    headers = _FakeSession.captured_posts[0]["kwargs"]["headers"]
    assert headers["Authorization"] == "Bearer secret"
    assert _FakeSession.captured_posts[0]["kwargs"]["allow_redirects"] is False
    timeout = _FakeSession.captured_kwargs[0]["timeout"]
    assert isinstance(timeout, aiohttp.ClientTimeout)
    assert timeout.total == 7.0


async def test_score_truncates_text_to_max_content_len() -> None:
    _FakeSession.outcomes = [_FakeResponse(200, _ok_payload({"x": 0.5}))]

    await _client().score("query", [{"id": "x", "text": "t" * 5000}])

    body = _FakeSession.captured_posts[0]["kwargs"]["data"].decode("utf-8")
    # state 里正文截断到 max_content_len=2000
    assert "t" * 2000 in body
    assert "t" * 2001 not in body


async def test_score_maps_timeout_to_transient_error() -> None:
    _FakeSession.outcomes = [TimeoutError(), TimeoutError()]

    with pytest.raises(AITransientError, match="超时"):
        await _client(max_retries=1).score("query", [{"id": "a", "text": "doc"}])

    assert len(_FakeSession.captured_posts) == 2  # 重试了一次


async def test_score_retries_5xx_then_succeeds() -> None:
    _FakeSession.outcomes = [
        _FakeResponse(503, headers={"Retry-After": "0"}),
        _FakeResponse(200, _ok_payload({"a": 0.8})),
    ]

    ranked = await _client(max_retries=1).score("query", [{"id": "a", "text": "doc"}])

    assert ranked == [{"id": "a", "score": 0.8}]
    assert len(_FakeSession.captured_posts) == 2


@pytest.mark.parametrize(
    ("status", "expected_type", "retryable"),
    [
        (400, AIInvalidRequestError, False),
        (422, AIInvalidRequestError, False),
        (403, AIAuthError, False),
        (500, AITransientError, True),
    ],
)
async def test_score_status_policy(
    status: int, expected_type: type[Exception], retryable: bool
) -> None:
    _FakeSession.outcomes = [_FakeResponse(status), _FakeResponse(status)]

    with pytest.raises(expected_type) as caught:
        await _client(max_retries=1).score("query", [{"id": "a", "text": "doc"}])

    assert caught.value.retryable is retryable
    if status in (400, 422, 500):
        assert caught.value.details.get("status_code") == status
    # 400/422 不重试;403 不在 429/5xx 重试白名单,同样一发即抛;500 重试一次
    assert len(_FakeSession.captured_posts) == (2 if status == 500 else 1)


async def test_score_maps_max_tokens_exceeded_to_context_error() -> None:
    _FakeSession.outcomes = [
        _FakeResponse(
            400,
            {"detail": {"error_type": "max_tokens_exceeded", "message": "too long"}},
        )
    ]

    from aimlab.sag.exceptions import LLMContextLengthError

    with pytest.raises(LLMContextLengthError):
        await _client().score("query", [{"id": "a", "text": "doc"}])


async def test_score_rejects_answer_key_mismatch() -> None:
    _FakeSession.outcomes = [_FakeResponse(200, _ok_payload({"0": 0.5, "1": 0.5}))]

    with pytest.raises(AIError, match="answers 键集合与 questions 不一致"):
        await _client().score("query", [{"id": "a", "text": "doc"}])


async def test_score_rejects_out_of_range_score() -> None:
    _FakeSession.outcomes = [_FakeResponse(200, _ok_payload({"a": 1.5}))]

    with pytest.raises(AIError, match="不是 \\[0,1\\] 内的数值"):
        await _client().score("query", [{"id": "a", "text": "doc"}])


async def test_score_rejects_non_numeric_score() -> None:
    _FakeSession.outcomes = [_FakeResponse(200, _ok_payload({"a": "high"}))]

    with pytest.raises(AIError, match="不是 \\[0,1\\] 内的数值"):
        await _client().score("query", [{"id": "a", "text": "doc"}])


async def test_score_accepts_wrapped_noul_answer_shape() -> None:
    _FakeSession.outcomes = [_FakeResponse(200, _ok_payload({"a": {"type": "noul", "noul": 0.7}}))]

    ranked = await _client().score("query", [{"id": "a", "text": "doc"}])

    assert ranked == [{"id": "a", "score": 0.7}]


async def test_score_rejects_missing_model_or_usage_metadata() -> None:
    _FakeSession.outcomes = [
        _FakeResponse(
            200,
            {
                "answers": {"a": 0.5},
                "model": "jev-test",
                "usage": {"input_tokens": -1, "output_tokens": 0},
            },
        )
    ]

    with pytest.raises(AIError, match="usage.input_tokens 非法"):
        await _client().score("query", [{"id": "a", "text": "doc"}])


async def test_score_empty_documents_returns_empty_without_request() -> None:
    ranked = await _client().score("query", [])

    assert ranked == []
    assert _FakeSession.captured_posts == []
