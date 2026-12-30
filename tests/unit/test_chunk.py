"""DataEngine.chunk 只切不存路径单测(免真机:纯 CPU,无 DB/ES/LLM,无需 start)。"""

from __future__ import annotations

from pathlib import Path

import pytest

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig, RelationalConfig
from aimlab.sag.modules.load.chunking.tokenizer import TokenizerTokenEstimator
from aimlab.sag.modules.load.parser import MarkdownParser
from aimlab.sag.pipeline import (
    ChunkOptions,
    ChunkSet,
    DocumentSource,
    EmptyPolicy,
    FileSource,
    SourceDescriptor,
    TextSource,
)

_DOC = "# Acme\n\nAcme Corp was founded by Jane Smith in 2010.\n\n## Growth\n\nIn 2015 Acme acquired Globex.\n"


def _engine() -> DataEngine:
    cfg = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(provider="mysql", user="u", password="p", database="d"),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    return DataEngine(cfg)


async def test_chunk_from_string_without_start() -> None:
    engine = _engine()  # 注意:未 start
    parsed = await engine.parse(
        TextSource(text=_DOC, descriptor=SourceDescriptor(source_type="text"))
    )
    res = await engine.chunk(parsed)
    assert isinstance(res, ChunkSet)
    assert res.stats.chunk_count >= 1
    assert res.stats.chunk_count == len(res.chunks)
    assert any(c.content for c in res.chunks)


async def test_chunk_from_file(tmp_path: Path) -> None:
    p = tmp_path / "acme.md"
    p.write_text(_DOC, encoding="utf-8")

    engine = _engine()
    res_path = await engine.chunk(await engine.parse(FileSource(path=str(p))))
    res_str = await engine.chunk(await engine.parse(FileSource(path=str(p))))
    res_content = await engine.chunk(
        await engine.parse(TextSource(text=_DOC, descriptor=SourceDescriptor(source_type="text")))
    )

    assert len(res_path.chunks) == len(res_str.chunks) == len(res_content.chunks)


async def test_chunk_respects_max_tokens() -> None:
    engine = _engine()
    long_doc = "# Doc\n\n" + ("Sentence about Acme and Globex. " * 400)
    parsed = await engine.parse(
        TextSource(text=long_doc, descriptor=SourceDescriptor(source_type="text"))
    )
    small = await engine.chunk(parsed, ChunkOptions(max_tokens=128))
    big = await engine.chunk(parsed, ChunkOptions(max_tokens=4000))
    # 更小的 max_tokens 应切出不少于更大 max_tokens 的块数
    assert small.chunk_count >= big.chunk_count >= 1


async def test_standard_chunking_preserves_sentence_separators() -> None:
    engine = _engine()
    document = "# Thomas C. Sudhof\nIntroduction\nFirst sentence. Second sentence."
    parsed = await engine.parse(
        TextSource(text=document, descriptor=SourceDescriptor(source_type="text"))
    )

    result = await engine.chunk(
        parsed,
        ChunkOptions(strategy="standard", max_tokens=1000),
    )

    assert result.chunk_count == 1
    assert result.chunks[0].content == document
    assert result.chunks[0].raw_content == document


async def test_standard_budget_counts_internal_separators_and_honors_large_windows() -> None:
    engine = _engine()
    text = "".join(f"Pump {i}: OK\n" for i in range(300))
    parsed = await engine.parse(DocumentSource(content=text))
    estimator = TokenizerTokenEstimator()
    counts = []
    for maximum in (32, 100, 1000, 3000):
        result = await engine.chunk(parsed, ChunkOptions(max_tokens=maximum))
        counts.append(len(result.chunks))
        assert "".join(chunk.raw_content for chunk in result.chunks) == text
        for chunk in result.chunks:
            assert chunk.token_count == estimator.estimate_tokens(chunk.content) <= maximum
            assert chunk.content == "".join(section.content for section in chunk.sections).strip()
    assert counts[0] > counts[1] > counts[2] > counts[3] == 1


@pytest.mark.parametrize("overlap", [0, 8, 31])
async def test_overlapping_text_preserves_unicode_sections_and_the_final_budget(
    overlap: int,
) -> None:
    engine = _engine()
    text = "第一段。\n" + "高压泵🛠️正常。" * 24 + "`" + "检验完成" * 24 + "`"
    parsed = await engine.parse(DocumentSource(content=text))
    estimator = TokenizerTokenEstimator()
    options = ChunkOptions(strategy="overlap", max_tokens=32, overlap_tokens=overlap)
    result = await engine.chunk(parsed, options)
    assert "".join(chunk.raw_content for chunk in result.chunks) == text
    assert "".join(section.content for chunk in result.chunks for section in chunk.sections) == text
    previous = ""
    repeated = 0
    for chunk in result.chunks:
        assert chunk.token_count == estimator.estimate_tokens(chunk.content) <= options.max_tokens
        body = chunk.raw_content.strip()
        assert chunk.content.endswith(body)
        if chunk.content != body:
            repeated += 1
            prefix = chunk.content.removesuffix("\n" + body)
            assert previous.endswith(prefix)
            assert estimator.estimate_tokens(prefix) <= overlap
        previous = body
    assert bool(repeated) == bool(overlap)


async def test_standard_chunking_preserves_fine_grained_sections() -> None:
    engine = _engine()
    document = (
        "# Roadmap\nOverview.\n\n## Q1\nBuild the storage layer.\n\n## Q2\nShip graph retrieval.\n"
    )
    parsed = await engine.parse(
        TextSource(text=document, descriptor=SourceDescriptor(source_type="text"))
    )

    result = await engine.chunk(parsed, ChunkOptions(strategy="standard", max_tokens=4000))

    assert result.chunk_count == 1
    sections = result.chunks[0].sections
    assert len(sections) >= 3
    assert [section.order_index for section in sections] == sorted(
        section.order_index for section in sections
    )
    assert {section.heading for section in sections} >= {"Roadmap", "Q1", "Q2"}


async def test_index_uses_deterministic_generation_scoped_section_ids() -> None:
    from aimlab.sag._pipeline_adapters import BuiltinIndexAdapter
    from aimlab.sag.db import ArticleSection, SourceChunk

    class Session:
        def __init__(self) -> None:
            self.rows = []

        def add(self, row) -> None:
            self.rows.append(row)

        async def flush(self) -> None:
            return None

    engine = _engine()
    parsed = await engine.parse(
        TextSource(
            text="# Root\nIntro.\n\n## Detail\nEvidence.",
            descriptor=SourceDescriptor(source_type="text"),
        )
    )
    chunks = await engine.chunk(parsed, ChunkOptions(strategy="standard", max_tokens=4000))

    first = Session()
    second = Session()
    await BuiltinIndexAdapter._insert_chunks(
        first,
        source_id="article-1",
        data_source_id="data-source-1",
        physical_type="ARTICLE",
        chunks=chunks,
        generation_id="generation-1",
    )
    await BuiltinIndexAdapter._insert_chunks(
        second,
        source_id="article-1",
        data_source_id="data-source-1",
        physical_type="ARTICLE",
        chunks=chunks,
        generation_id="generation-1",
    )

    first_sections = [row for row in first.rows if isinstance(row, ArticleSection)]
    second_sections = [row for row in second.rows if isinstance(row, ArticleSection)]
    indexed_chunks = [row for row in first.rows if isinstance(row, SourceChunk)]
    assert len(first_sections) == sum(len(chunk.sections) or 1 for chunk in chunks.chunks)
    assert [row.id for row in first_sections] == [row.id for row in second_sections]
    assert all(row.generation_id == "generation-1" for row in first_sections)
    assert indexed_chunks[0].references == [row.id for row in first_sections]


async def test_heading_strict_matches_markdown_parser_chunking() -> None:
    engine = _engine()
    document = (
        "# Repeated\n"
        "First document. It keeps sentence spaces.\n\n"
        "# Repeated\n"
        "Second document.\n\n"
        "## Thomas C. Sudhof\n"
        "Nested document.\n"
    )
    parsed = await engine.parse(
        TextSource(text=document, descriptor=SourceDescriptor(source_type="text"))
    )

    result = await engine.chunk(parsed, ChunkOptions(strategy="heading_strict"))
    parsed_plan = await MarkdownParser(
        max_tokens=1000,
        chunk_mode="heading_strict",
    ).parse_content_with_plan_async(document)

    assert [chunk.content for chunk in result.chunks] == [
        chunk.content for chunk in parsed_plan.source_chunks
    ]
    assert [chunk.heading for chunk in result.chunks] == [
        "Repeated",
        "Repeated",
        "Thomas C. Sudhof",
    ]
    assert result.chunks[0].content == ("# Repeated\nFirst document. It keeps sentence spaces.")
    assert all(len(chunk.references) == 1 for chunk in result.chunks)
    assert all(chunk.metadata["chunk_strategy"] == "heading_strict" for chunk in result.chunks)


async def test_heading_strict_does_not_split_long_heading_block_by_tokens() -> None:
    engine = _engine()
    document = "# Long\n\n" + ("Sentence about Acme and Globex. " * 400)
    parsed = await engine.parse(
        TextSource(text=document, descriptor=SourceDescriptor(source_type="text"))
    )

    result = await engine.chunk(
        parsed,
        ChunkOptions(strategy="heading_strict", max_tokens=32),
    )

    assert result.chunk_count == 1
    assert result.chunks[0].content == document.strip()
    assert (result.chunks[0].token_count or 0) > 32


@pytest.mark.parametrize("bad", ["", "   "])
async def test_chunk_empty_is_safe(bad: str) -> None:
    engine = _engine()
    parsed = await engine.parse(
        TextSource(text=bad, descriptor=SourceDescriptor(source_type="text"))
    )
    res = await engine.chunk(parsed, ChunkOptions(empty_policy=EmptyPolicy.RETURN_EMPTY))
    assert isinstance(res, ChunkSet)
    assert res.stats.chunk_count == len(res.chunks)
