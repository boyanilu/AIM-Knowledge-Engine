from __future__ import annotations

from typing import Any

from aimlab.sag._pipeline_adapters import BuiltinIndexAdapter
from aimlab.sag.db import ArticleSection, SourceChunk
from aimlab.sag.modules.load.chunking.assembler.generic import PolicyBasedSourceChunkAssembler
from aimlab.sag.modules.load.chunking.types import InputDocument, SectionDraft
from aimlab.sag.pipeline import (
    CancellationToken,
    ChunkItem,
    ChunkOptions,
    ChunkSet,
    ChunkStage,
    ChunkStats,
    ParseOptions,
    ParseStage,
    PipelineContext,
    SectionItem,
    SourceDescriptor,
    TextSource,
)


class _Enricher:
    fingerprint = "fake-image-v1"

    def __init__(self, sha256: str = "abc") -> None:
        self.sha256 = sha256

    async def enrich_many(self, blocks, *, source_path, cancellation):
        _ = (source_path, cancellation)
        output = []
        for block in blocks:
            if block.block_type == "image":
                metadata = dict(block.metadata)
                metadata["image_enrichment"] = {
                    "status": "success",
                    "image_src": metadata["image_src"],
                    "semantic_text": "[IMAGE]\n\nalt: roadmap\n\n内容:\nBeta 版本将于 3 月发布\n\n[/IMAGE]",
                    "image_sha256": self.sha256,
                    "analyzer_fingerprint": self.fingerprint,
                }
                block = block.model_copy(
                    update={
                        "content": metadata["image_enrichment"]["semantic_text"],
                        "metadata": metadata,
                    }
                )
            output.append(block)
        return tuple(output)

    async def aclose(self) -> None:
        return None


class _LengthEstimator:
    @staticmethod
    def estimate_tokens(text: str) -> int:
        return len(text)


async def _parsed_and_chunks(strategy: str = "standard", *, sha256: str = "abc"):
    markdown = "# Plan\n\nBefore\n\n![roadmap](./roadmap.png)\n\nAfter"
    context = PipelineContext(image_enricher=_Enricher(sha256))
    parsed = await ParseStage().run(
        TextSource(text=markdown, descriptor=SourceDescriptor(source_type="text")),
        context=context,
    )
    chunks = await ChunkStage().run(
        parsed,
        ChunkOptions(strategy=strategy, min_content_length=1),
        context=PipelineContext(cancellation=CancellationToken()),
    )
    return parsed, chunks


async def test_standard_assembler_merges_text_and_image_sections() -> None:
    parsed, chunks = await _parsed_and_chunks()

    assert [block.block_type for block in parsed.blocks] == ["text", "image", "text"]
    assert len(chunks.chunks) == 1
    mixed = chunks.chunks[0]
    assert mixed.chunk_type == "TEXT"
    assert mixed.metadata["assembler"] == "generic"
    section_types = [section.section_type for section in mixed.sections]
    assert mixed.metadata["section_types"] == section_types
    image_index = section_types.index("IMAGE")
    assert "TEXT" in section_types[:image_index]
    assert "TEXT" in section_types[image_index + 1 :]
    assert "Before" in mixed.content
    assert "Beta 版本将于 3 月发布" in mixed.content
    assert "After" in mixed.content
    assert "![roadmap](./roadmap.png)" in (mixed.raw_content or "")
    reference_keys = [reference.key for reference in mixed.references]
    assert "image-1" in reference_keys
    assert reference_keys.index("image-1") > 0
    assert reference_keys.index("image-1") < len(reference_keys) - 1


async def test_heading_strict_keeps_image_semantics_and_section() -> None:
    _, chunks = await _parsed_and_chunks("heading_strict")
    image = next(chunk for chunk in chunks.chunks if chunk.chunk_type == "IMAGE")
    assert "Beta 版本将于 3 月发布" in image.content
    assert image.sections[0].section_type == "IMAGE"


async def test_overlap_strategy_also_assembles_adjacent_text_and_image() -> None:
    _, chunks = await _parsed_and_chunks("overlap")

    assert len(chunks.chunks) == 1
    section_types = [section.section_type for section in chunks.chunks[0].sections]
    image_index = section_types.index("IMAGE")
    assert "TEXT" in section_types[:image_index]
    assert "TEXT" in section_types[image_index + 1 :]
    assert "[IMAGE]" in chunks.chunks[0].content


def test_large_image_section_stays_whole_in_its_own_chunk() -> None:
    assembler = PolicyBasedSourceChunkAssembler(
        source_chunk_max_tokens=1_000,
        standalone_block_max_tokens=600,
    )
    assembler.token_estimator = _LengthEstimator()
    sections = [
        SectionDraft(0, 1, "Plan", "before", "before", "TEXT", {}),
        SectionDraft(
            1,
            2,
            "Plan",
            "i" * 700,
            "![roadmap](./roadmap.png)",
            "IMAGE",
            {"keep_if_short": True},
        ),
        SectionDraft(2, 3, "Plan", "after", "after", "TEXT", {}),
    ]

    chunks = assembler.assemble_chunks(InputDocument(content=""), sections)

    assert [chunk.section_order_indices for chunk in chunks] == [[0], [1], [2]]
    assert chunks[1].content == "i" * 700
    assert chunks[1].chunk_type == "IMAGE"


async def test_image_digest_changes_source_and_chunk_versions() -> None:
    _, first = await _parsed_and_chunks(sha256="first")
    _, second = await _parsed_and_chunks(sha256="second")

    assert first.source_version != second.source_version
    assert first.chunk_version != second.chunk_version


async def test_without_enricher_markdown_image_remains_text() -> None:
    parsed = await ParseStage().run(
        TextSource(
            text="before ![x](x.png) after",
            descriptor=SourceDescriptor(source_type="text"),
        )
    )
    assert [block.block_type for block in parsed.blocks] == ["text"]


async def test_image_raw_markdown_respects_preserve_raw_false() -> None:
    parsed = await ParseStage().run(
        TextSource(
            text="![roadmap](./roadmap.png)",
            descriptor=SourceDescriptor(source_type="text"),
        ),
        ParseOptions(preserve_raw=False),
        context=PipelineContext(image_enricher=_Enricher()),
    )

    image = next(block for block in parsed.blocks if block.block_type == "image")
    assert image.raw_content is None
    assert "roadmap.png" not in image.content


async def test_storage_projection_keeps_mixed_text_and_image_section_references() -> None:
    text_section = SectionItem(
        order_index=0,
        render_group_index=0,
        heading="Plan",
        content="release context",
        raw_content="release context\n",
        section_type="TEXT",
        metadata={"block_id": "text-0"},
    )
    image_section = SectionItem(
        order_index=1,
        render_group_index=0,
        heading="Plan",
        content="image semantics",
        raw_content="![roadmap](./roadmap.png)",
        section_type="IMAGE",
        metadata={"image_src": "./roadmap.png", "image_enrichment": {"status": "success"}},
    )
    chunks = ChunkSet(
        descriptor=SourceDescriptor(
            data_source_id="00000000-0000-0000-0000-000000000001",
            source_type="article",
        ),
        source_version="source-v1",
        chunk_version="chunk-v1",
        chunks=(
            ChunkItem(
                client_key="chunk-0",
                rank=0,
                heading="Plan",
                content="release context\nimage semantics",
                raw_content="release context\n![roadmap](./roadmap.png)",
                chunk_type="TEXT",
                sections=(text_section, image_section),
            ),
        ),
        stats=ChunkStats(input_units=1, chunk_count=1),
    )

    class _Session:
        def __init__(self) -> None:
            self.rows: list[Any] = []

        def add(self, row: Any) -> None:
            self.rows.append(row)

        async def flush(self) -> None:
            return None

    session = _Session()
    _, _, references = await BuiltinIndexAdapter._insert_chunks(
        session,
        source_id="00000000-0000-0000-0000-000000000002",
        data_source_id="00000000-0000-0000-0000-000000000001",
        physical_type="ARTICLE",
        chunks=chunks,
    )

    stored_sections = [row for row in session.rows if isinstance(row, ArticleSection)]
    stored_chunk = next(row for row in session.rows if isinstance(row, SourceChunk))
    assert [section.type for section in stored_sections] == ["TEXT", "IMAGE"]
    assert stored_sections[1].image_url == "./roadmap.png"
    assert stored_chunk.references == [section.id for section in stored_sections]
    assert references["chunk-0"] == [section.id for section in stored_sections]
