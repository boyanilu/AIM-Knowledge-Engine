"""Offline checks of DashScope's real request encoder and AIM's image identity."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict

import httpx
import pytest

from aimlab.sag.config import EmbeddingConfig
from aimlab.sag.exceptions import (
    AIAuthError,
    AIError,
    AIInvalidRequestError,
    AITransientError,
    ConfigError,
)
from aimlab.sag.multimodal import embedding
from aimlab.sag.multimodal.embedding import (
    DashScopeEmbeddingAdapter,
    dashscope_base_url,
    image_data_uri,
    is_qwen_vl_embedding,
)

MODEL = "gateway/Qwen3-VL-Embedding:V2"
ENDPOINT = "https://gateway.invalid/team/api/v1"
RESOURCE = "/services/embeddings/multimodal-embedding/multimodal-embedding"


def config(**changes):
    return EmbeddingConfig(
        model=MODEL,
        base_url="https://gateway.invalid/team/compatible-mode/v1/",
        api_key="fixture-only",
        schema_dimensions=2,
        request_dimensions=2,
        max_tokens=8192,
        max_retries=0,
    ).model_copy(update=changes)


@pytest.fixture
def sdk(monkeypatch):
    """Leave the native SDK in charge of authentication, batching payloads and error parsing."""
    requests: list[httpx.Request] = []
    responses: list[httpx.Response] = []
    clients: list[httpx.AsyncClient] = []

    def respond(request):
        requests.append(request)
        if responses:
            return responses.pop(0)
        contents = json.loads(request.content)["input"]["contents"]
        rows = [{"index": i, "embedding": [float(i), 1.0]} for i in reversed(range(len(contents)))]
        return httpx.Response(200, json={"output": {"embeddings": rows}})

    init = httpx.AsyncClient.__init__

    def mock_client(self, *args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(respond)
        init(self, *args, **kwargs)
        clients.append(self)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", mock_client)
    return requests, responses, clients


def test_existing_image_identity_and_gateway_paths_are_preserved():
    assert is_qwen_vl_embedding(MODEL)
    assert not is_qwen_vl_embedding("qwen3-vl-embedding-preview")
    assert dashscope_base_url(ENDPOINT + RESOURCE + "/") == ENDPOINT
    adapter = DashScopeEmbeddingAdapter(config())
    assert asdict(adapter.prepare_input("图 1")) == {
        "wire_text": "图 1",
        "model_identity": {
            "provider": "dashscope",
            "endpoint": ENDPOINT,
            "model": MODEL,
            "output_options_json": '{"max_tokens":8192,"request_dimensions":2,"schema_dimensions":2}',
            "formatter_version": "dashscope.multimodal.text.v1",
        },
    }
    rotated = DashScopeEmbeddingAdapter(config(api_key="rotated", timeout=15))
    assert adapter.reuse_identity() == rotated.reuse_identity()
    assert adapter.client is None
    with pytest.raises(AIInvalidRequestError):
        DashScopeEmbeddingAdapter(config(base_url="https://user:password@host.invalid/v1"))


async def test_native_text_image_and_joint_inputs_share_space(sdk, monkeypatch):
    requests, _, clients = sdk
    monkeypatch.setattr(embedding, "truncate_for_embedding", lambda text, limit: text[:limit])
    adapter = DashScopeEmbeddingAdapter(config(max_tokens=3))
    data = b"\x00\x01\xff"
    uri = "data:image/bmp;base64,AAH/"
    try:
        assert await adapter.batch_generate_multimodal([]) == []
        with pytest.raises(AIInvalidRequestError):
            await adapter.embed()
        with pytest.raises(AIInvalidRequestError, match="inline"):
            await adapter.generate_multimodal({"image": "file:///local.png"})
        assert not requests
        assert await adapter.embed(text="abcd") == [0.0, 1.0]
        assert await adapter.embed(image=data, mime_type="image/bmp") == [0.0, 1.0]
        assert await adapter.embed(text="abcd", image=data, mime_type="image/bmp") == [0.0, 1.0]
        for request, item in zip(
            requests, [{"text": "abc"}, {"image": uri}, {"image": uri, "text": "abc"}], strict=True
        ):
            assert str(request.url) == ENDPOINT + RESOURCE
            assert request.headers["authorization"] == "Bearer fixture-only"
            assert json.loads(request.content) == {
                "input": {"contents": [item]},
                "parameters": {"dimension": 2},
                "model": MODEL,
            }
    finally:
        await adapter.close()
        await adapter.close()
    assert clients and all(client.is_closed for client in clients)


async def test_batches_restore_order_without_overwriting_items_or_sending_implicit_keys(
    sdk, monkeypatch
):
    requests, _, _ = sdk
    monkeypatch.setenv("DASHSCOPE_API_KEY", "unrelated")
    adapter = DashScopeEmbeddingAdapter(config(request_dimensions=None), keyless=True)
    image = {"image": image_data_uri(b"bytes", "image/png")}
    items = [{"text": str(i)} for i in range(20)] + [image]
    try:
        vectors = await adapter.batch_generate_multimodal(items)
        assert vectors == [[float(i), 1.0] for i in range(20)] + [[0.0, 1.0]]
        assert all("authorization" not in request.headers for request in requests)
        payloads = [json.loads(request.content) for request in requests]
        assert [p["input"]["contents"] for p in payloads] == [items[:20], [image]]
        assert all("dimension" not in p["parameters"] for p in payloads)
    finally:
        await adapter.close()


async def test_inferred_width_remains_consistent_across_provider_sub_batches(sdk):
    _, responses, _ = sdk
    for rows in (
        [{"index": i, "embedding": [1, 0]} for i in range(20)],
        [{"index": 0, "embedding": [1, 0, 0]}],
    ):
        responses.append(httpx.Response(200, json={"output": {"embeddings": rows}}))
    adapter = DashScopeEmbeddingAdapter(config(schema_dimensions=None, request_dimensions=None))
    try:
        with pytest.raises(AIError, match="invalid vector dimension"):
            await adapter.batch_generate(["query"] * 21)
    finally:
        await adapter.close()


async def test_native_sdk_retries_only_the_failed_sub_batch(sdk):
    requests, responses, _ = sdk
    rows = [{"index": i, "embedding": [1, 0]} for i in range(20)]
    responses.extend(
        [
            httpx.Response(200, json={"output": {"embeddings": rows}}),
            httpx.Response(503, headers={"Retry-After": "0.01"}, json={"code": "InternalError"}),
        ]
    )
    adapter = DashScopeEmbeddingAdapter(config(max_retries=1))
    try:
        assert await adapter.batch_generate(["query"] * 21) == [[1.0, 0.0]] * 20 + [[0.0, 1.0]]
        assert [len(json.loads(req.content)["input"]["contents"]) for req in requests] == [20, 1, 1]
    finally:
        await adapter.close()


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ({"code": "InvalidApiKey", "message": "invalid"}, AIAuthError),
        ({"code": "Throttling", "message": "busy"}, AITransientError),
        ({"output": {"embeddings": [{"index": 1, "embedding": [1, 2]}]}}, AIError),
        ({"output": {"embeddings": [{"index": 0, "embedding": [1]}]}}, AIError),
        ({"output": {"embeddings": [{"index": 0, "embedding": [0, 0]}]}}, AIError),
        ({"output": {"embeddings": [{"index": 0, "embedding": [1e-40, 0]}]}}, AIError),
        ({"output": {"embeddings": [{"index": 0, "embedding": [1e30, 0]}]}}, AIError),
    ],
)
async def test_failures_are_reported_at_the_provider_boundary(sdk, body, error):
    requests, responses, _ = sdk
    responses.append(httpx.Response(200, json=body))
    adapter = DashScopeEmbeddingAdapter(config())
    try:
        with pytest.raises(error):
            await adapter.generate("query")
        assert len(requests) == 1
    finally:
        await adapter.close()


async def test_optional_dependency_needed_only_when_sending(monkeypatch):
    monkeypatch.setitem(sys.modules, "dashscope", None)
    adapter = DashScopeEmbeddingAdapter(config())
    assert adapter.prepare_input("test").wire_text == "test"
    with pytest.raises(ConfigError, match="multimodal"):
        await adapter.embed(text="query")
