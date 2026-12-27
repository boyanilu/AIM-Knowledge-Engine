from __future__ import annotations

import pytest

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.pipeline import (
    ChunkSetRef,
    EventSetRef,
    PipelineComponents,
    SearchHit,
    SearchOptions,
    SearchRequest,
    SearchResult,
    SearchScope,
    SourceDescriptor,
    TextSource,
)

pytestmark = pytest.mark.integration


class _ImageEnricher:
    fingerprint = "external-image-v1"

    def __init__(self) -> None:
        self.closed = False

    async def enrich_many(self, blocks, *, source_path, cancellation):
        del source_path, cancellation
        enriched = []
        for block in blocks:
            if block.block_type == "image":
                semantic_text = (
                    "[IMAGE]\n\nalt: roadmap\n\n内容:\n"
                    "Acme Beta 版本计划于 2026 年 3 月发布\n\n[/IMAGE]"
                )
                metadata = dict(block.metadata)
                metadata["image_enrichment"] = {
                    "status": "success",
                    "image_src": metadata["image_src"],
                    "alt_text": metadata["alt_text"],
                    "image_sha256": "image-sha",
                    "semantic_text": semantic_text,
                    "analysis": {
                        "objects": ["Acme", "Beta"],
                        "scene": "产品路线图",
                        "explain": {"Beta": "计划于 2026 年 3 月发布"},
                        "ocr_text": "Acme Beta 2026 年 3 月",
                        "reasoning": "Beta 版本计划于 2026 年 3 月发布",
                    },
                    "analyzer_fingerprint": self.fingerprint,
                }
                block = block.model_copy(update={"content": semantic_text, "metadata": metadata})
            enriched.append(block)
        return tuple(enriched)

    async def aclose(self) -> None:
        self.closed = True


class _Index:
    def __init__(self) -> None:
        self.chunks = None

    async def index(self, chunks, descriptor, options):
        del options
        self.chunks = chunks
        mapping = {item.client_key: f"stored-{item.client_key}" for item in chunks.chunks}
        return ChunkSetRef(
            data_source_id=descriptor.data_source_id,
            source_type=descriptor.source_type,
            source_id=descriptor.source_id,
            source_version=chunks.source_version,
            chunk_version=chunks.chunk_version,
            chunk_ids=tuple(mapping.values()),
            client_key_to_chunk_id=mapping,
            relation_status="succeeded",
            vector_status="succeeded",
        )


class _Extract:
    async def extract(self, target, options, *, cancellation=None):
        del options
        return EventSetRef(
            data_source_id=target.data_source_id,
            source_type=target.source_type,
            source_id=target.source_id,
            source_version=target.source_version,
            chunk_version=target.chunk_version,
            extract_version="image-events-v1",
            chunk_ids=target.chunk_ids,
            event_ids=("event-from-image",),
            relation_status="succeeded",
            vector_status="succeeded",
        )


class _Search:
    def __init__(self, index: _Index) -> None:
        self.index = index

    async def search(self, request):
        image = next(
            item
            for item in self.index.chunks.chunks
            if any(section.section_type == "IMAGE" for section in item.sections)
        )
        return SearchResult(
            query=request.query,
            original_query=request.query,
            chunks=(
                SearchHit(
                    id="stored-image-chunk",
                    source_id="image-source",
                    data_source_id="ds",
                    content=image.content,
                    metadata={
                        "chunk_type": image.chunk_type,
                        "references": ["stored-image-section"],
                    },
                ),
            ),
        )


async def test_external_components_image_ingest_extract_search_chain() -> None:
    image_enricher = _ImageEnricher()
    index = _Index()
    lifecycle: list[str] = []

    async def validate() -> None:
        lifecycle.append("validated")

    async def close() -> None:
        await image_enricher.aclose()
        lifecycle.append("closed")

    components = PipelineComponents(
        image_enricher=image_enricher,
        index_adapter=index,
        extract_adapter=_Extract(),
        search_adapter=_Search(index),
        validate_contract=validate,
        aclose=close,
    )
    config = EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="unused", model="unused"),
        embedding=EmbeddingConfig(model="unused"),
    )
    descriptor = SourceDescriptor(
        data_source_id="ds",
        source_type="text",
        source_id="image-source",
    )

    async with DataEngine.from_components(config=config, components=components) as engine:
        chunk_ref = await engine.ingest(
            TextSource(
                text="# 发布计划\n\n![roadmap](bucket/roadmap.png)",
                descriptor=descriptor,
            )
        )
        event_ref = await engine.extract(chunk_ref)
        result = await engine.search(
            SearchRequest(
                query="Beta 什么时候发布",
                scope=SearchScope(data_source_ids=("ds",)),
                options=SearchOptions(strategy="vector", return_type="chunk"),
            )
        )

        image_chunks = [
            item
            for item in index.chunks.chunks
            if any(section.section_type == "IMAGE" for section in item.sections)
        ]
        assert len(image_chunks) == 1
        assert image_chunks[0].sections[0].section_type == "TEXT"
        assert any(section.section_type == "IMAGE" for section in image_chunks[0].sections)
        assert "2026 年 3 月" in image_chunks[0].content
        assert event_ref.event_ids == ("event-from-image",)
        assert result.chunks[0].metadata == {
            "chunk_type": "TEXT",
            "references": ["stored-image-section"],
        }

    assert lifecycle == ["validated", "closed"]
    assert image_enricher.closed is True
