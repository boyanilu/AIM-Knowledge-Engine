from __future__ import annotations

from aimlab.sag.pipeline import (
    ChunkOptions,
    ChunkStage,
    ParseStage,
    SourceDescriptor,
    TextSource,
)

_TABLE_DOCUMENT = (
    "# Metrics\n"
    "Before the table.\n\n"
    "| Name | Value |\n"
    "| --- | ---: |\n"
    "| Alpha | 1 |\n"
    "| Beta | 2 |\n"
    "| Gamma | 3 |\n\n"
    "After the table.\n"
)


async def _parsed(content: str = _TABLE_DOCUMENT):
    return await ParseStage().run(
        TextSource(text=content, descriptor=SourceDescriptor(source_type="text"))
    )


async def test_markdown_table_uses_one_table_pipeline_end_to_end() -> None:
    parsed = await _parsed()

    chunks = await ChunkStage().run(parsed, ChunkOptions(max_tokens=64))

    assert [block.block_type for block in parsed.blocks] == ["text", "table", "text"]
    assert [chunk.chunk_type for chunk in chunks.chunks] == ["TEXT", "TABLE", "TEXT"]
    table_chunk = chunks.chunks[1]
    assert table_chunk.content.startswith("| Name | Value |")
    assert [section.section_type for section in table_chunk.sections] == [
        "TABLE",
        "TABLE",
        "TABLE",
        "TABLE",
    ]
    assert table_chunk.references[0].key.endswith(":header")
    assert chunks.metadata["table_chunker_implementation"] == "markdown-table-2"


async def test_overlap_never_crosses_a_table_boundary() -> None:
    parsed = await _parsed()

    chunks = await ChunkStage().run(
        parsed,
        ChunkOptions(strategy="overlap", max_tokens=64, overlap_tokens=8),
    )

    table_index = next(
        index for index, chunk in enumerate(chunks.chunks) if chunk.chunk_type == "TABLE"
    )
    assert chunks.chunks[table_index].content.startswith("| Name | Value |")
    assert chunks.chunks[table_index + 1].content.startswith("After the table.")


async def test_heading_strict_keeps_the_original_heading_block_whole() -> None:
    content = "# First\nIntro.\n| A | B |\n| --- | --- |\n| 1 | 2 |\n# Second\nTail.\n"
    parsed = await _parsed(content)

    chunks = await ChunkStage().run(parsed, ChunkOptions(strategy="heading_strict"))

    assert len(chunks.chunks) == 2
    assert chunks.chunks[0].heading == "First"
    assert "| 1 | 2 |" in chunks.chunks[0].content
    assert chunks.chunks[1].heading == "Second"


async def test_table_chunking_is_deterministic() -> None:
    parsed = await _parsed()

    first = await ChunkStage().run(parsed, ChunkOptions(max_tokens=64))
    second = await ChunkStage().run(parsed, ChunkOptions(max_tokens=64))

    assert first.chunk_version == second.chunk_version
    assert [chunk.model_dump(mode="json") for chunk in first.chunks] == [
        chunk.model_dump(mode="json") for chunk in second.chunks
    ]
