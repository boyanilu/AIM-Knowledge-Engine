"""Exercise the public data engine with a real index and an in-process embedding provider."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.core.adapters import defaults, registry
from aimlab.sag.exceptions import (
    AIInvalidRequestError,
    AITransientError,
    ConfigError,
    InvalidInputError,
)
from aimlab.sag.multimodal import DashScopeEmbeddingAdapter, ImageIndex, encode_image_batch


def _config(path, model="qwen3-vl-embedding"):
    return EngineConfig(
        data_dir=str(path),
        storage_mode="normal",
        llm=LLMConfig(api_key="offline", model="fixture"),
        embedding=EmbeddingConfig(
            model=model,
            api_key="offline",
            base_url="https://fixture.invalid/compatible-mode/v1",
            schema_dimensions=3,
        ),
    )


async def test_data_engine_uses_one_space_and_limits_image_search_to_its_source(
    tmp_path, monkeypatch
):
    config = _config(tmp_path)
    encode = AsyncMock(return_value=[[0.0, 1.0, 0.0]])
    monkeypatch.setattr(DashScopeEmbeddingAdapter, "batch_generate_multimodal", encode)
    async with DataEngine(config, data_source_id="book", health_check=False) as engine:
        vector = await engine.embed(text="diagram", image=b"xy", mime_type="image/png")
        assert vector == [0, 1, 0]
        encode.assert_awaited_once_with(
            [{"image": "data:image/png;base64,eHk=", "text": "diagram"}]
        )
        assert await engine.embed(text="caption") == vector
        encode.assert_awaited_with([{"text": "caption"}])
        with pytest.raises(InvalidInputError):
            await engine.embed()
        assert await engine.search_images(vector) == []
        images = ImageIndex.open(config.vector)
        for source, revision in (("other", "active"), ("book", "old"), ("book", "active")):
            stored = [0, 0.8, 0.6] if (source, revision) == ("book", "active") else vector
            images.merge(
                (source, "doc", revision),
                3,
                [
                    {
                        "source_id": source,
                        "document_id": "doc",
                        "assets_dir": "doc.assets",
                        "image_path": "image.png",
                        "image_url": f"/image?publication={revision}",
                        "id": "doc:image.png",
                        "vector": stored,
                    }
                ],
            )
        assert await engine.search_images(vector, publications=()) == []
        (hit,) = await engine.search_images(vector=vector, publications=("active",), top_k=1)
        assert (hit["source_id"], hit["score"]) == ("book", 0.8)
        assert "vector" not in hit
    assert encode.await_count == 2


async def test_text_only_provider_rejects_images_and_never_searches_unbound_sources(tmp_path):
    config = _config(tmp_path, "text-embedding")
    async with DataEngine(config, health_check=False) as engine:
        with pytest.raises(ConfigError):
            await engine.embed(image=b"pixels")
        with pytest.raises(InvalidInputError):
            await engine.search_images([1, 0, 0])


def test_explicit_or_host_embedding_factory_is_respected(tmp_path, monkeypatch):
    config = _config(tmp_path).embedding
    assert isinstance(registry.create_embedding(config=config), DashScopeEmbeddingAdapter)
    assert isinstance(
        registry.create_embedding("openai", config=config), defaults.OpenAIEmbeddingAdapter
    )
    host = object()
    monkeypatch.setitem(registry._PROVIDERS["embedding"], "openai", lambda **kw: host)
    assert registry.create_embedding(config=config) is host


async def test_rejected_image_does_not_discard_preceding_results_or_retry_transient_errors():
    adapter = AsyncMock()
    adapter.batch_generate_multimodal.side_effect = [
        AIInvalidRequestError("invalid batch"),
        [[1, 0]],
        AIInvalidRequestError("bad image"),
        AITransientError("not available"),
    ]
    before = AsyncMock()
    items = [("a", {"text": "one"}), ("b", {"text": "two"})]
    attempts = encode_image_batch(adapter, items, before)
    assert await anext(attempts) == [("a", [1, 0])]
    assert before.await_count == 2
    assert await anext(attempts) == [("b", None)]
    with pytest.raises(AITransientError):
        await anext(encode_image_batch(adapter, items, before))
    assert before.await_count == 4
