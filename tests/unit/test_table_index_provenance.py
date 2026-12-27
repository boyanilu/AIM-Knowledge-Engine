from __future__ import annotations

from aimlab.sag._pipeline_adapters import BuiltinIndexAdapter
from aimlab.sag.db import ArticleSection, SourceChunk
from aimlab.sag.pipeline import (
    ChunkItem,
    ChunkOptions,
    ChunkSet,
    ChunkStage,
    ChunkStats,
    ParseStage,
    SectionItem,
    SourceDescriptor,
    TextSource,
)


class _Session:
    def __init__(self) -> None:
        self.rows = []

    def add(self, row) -> None:
        self.rows.append(row)

    async def flush(self) -> None:
        return None


async def test_repeated_table_header_is_persisted_once_and_shared() -> None:
    rows = "".join(f"| row-{index} | {'value ' * 30} |\n" for index in range(1, 5))
    document = "| Name | Value |\n| --- | --- |\n" + rows
    parsed = await ParseStage().run(TextSource(text=document))
    chunks = await ChunkStage().run(parsed, ChunkOptions(max_tokens=64))
    table_chunks = [chunk for chunk in chunks.chunks if chunk.chunk_type == "TABLE"]
    assert len(table_chunks) > 1

    session = _Session()
    await BuiltinIndexAdapter._insert_chunks(
        session,
        source_id="article-1",
        data_source_id="data-source-1",
        physical_type="ARTICLE",
        chunks=chunks,
        generation_id="generation-1",
    )

    sections = [row for row in session.rows if isinstance(row, ArticleSection)]
    persisted_chunks = [row for row in session.rows if isinstance(row, SourceChunk)]
    expected_orders = {section.order_index for chunk in table_chunks for section in chunk.sections}
    assert len(sections) == len(expected_orders)
    header_id = persisted_chunks[0].references[0]
    assert all(chunk.references[0] == header_id for chunk in persisted_chunks)
    assert [section.type for section in sections] == ["TABLE"] * len(sections)


async def test_index_persists_distinct_variants_of_one_section_order() -> None:
    # A large section split into parts keeps the same order_index but different
    # content (e.g. via PolicyBasedSourceChunkAssembler._split_large_section), so
    # each variant must get its own ArticleSection row instead of failing the ingest.
    first = SectionItem(
        order_index=0,
        render_group_index=1,
        content="header-a",
        section_type="TABLE",
    )
    conflicting = first.model_copy(update={"content": "header-b"})
    chunks = ChunkSet(
        descriptor=SourceDescriptor(source_type="text"),
        source_version="source-version",
        chunk_version="chunk-version",
        chunks=(
            ChunkItem(client_key="chunk-0", rank=0, content="a", sections=(first,)),
            ChunkItem(client_key="chunk-1", rank=1, content="b", sections=(conflicting,)),
        ),
        stats=ChunkStats(chunk_count=2),
    )

    session = _Session()
    await BuiltinIndexAdapter._insert_chunks(
        session,
        source_id="article-1",
        data_source_id="data-source-1",
        physical_type="ARTICLE",
        chunks=chunks,
        generation_id="generation-1",
    )

    sections = [row for row in session.rows if isinstance(row, ArticleSection)]
    persisted_chunks = [row for row in session.rows if isinstance(row, SourceChunk)]
    assert len(sections) == 2
    assert {section.content for section in sections} == {"header-a", "header-b"}
    assert persisted_chunks[0].references[0] != persisted_chunks[1].references[0]
