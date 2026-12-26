from __future__ import annotations

import importlib.util

import pytest

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig, RelationalConfig
from aimlab.sag.pipeline import (
    FileSource,
    ParseOptions,
    ParseStage,
    PipelineContext,
    SourceReaderRegistry,
    TextSource,
)
from aimlab.sag.pipeline.converters import ConvertedMarkdown, MarkItDownConverter
from aimlab.sag.pipeline.errors import SourceReadError


async def test_missing_markitdown_dependency_has_install_hint(monkeypatch, tmp_path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("name,value\nAda,1\n", encoding="utf-8")

    def missing_dependency():
        raise SourceReadError(
            "读取 CSV/XLSX 需要可选依赖；请安装 aimlab-sag[tables]",
            stage="parse",
            code="converter_dependency_missing",
        )

    monkeypatch.setattr(MarkItDownConverter, "_load_markitdown", staticmethod(missing_dependency))

    with pytest.raises(SourceReadError) as caught:
        await ParseStage().run(FileSource(path=str(path)))

    assert caught.value.code == "converter_dependency_missing"
    assert "aimlab-sag[tables]" in str(caught.value)


async def test_explicit_custom_converter_takes_priority(tmp_path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("ignored,by,custom,converter\n", encoding="utf-8")

    class Reader:
        called = False

        async def read(self, source, options):
            _ = source, options
            self.called = True
            return TextSource(text="# Custom\nConverted by host.\n", format_hint="markdown")

    reader = Reader()
    registry = SourceReaderRegistry()
    registry.register("custom", reader)

    parsed = await ParseStage().run(
        FileSource(path=str(path)),
        ParseOptions(converter="custom"),
        context=PipelineContext(source_readers=registry),
    )

    assert reader.called is True
    assert parsed.body == "# Custom\nConverted by host.\n"
    assert parsed.metadata["original_format"] == "markdown"


@pytest.mark.skipif(
    importlib.util.find_spec("markitdown") is None, reason="tables extra not installed"
)
async def test_csv_automatically_converts_to_table_blocks_and_chunks(tmp_path) -> None:
    path = tmp_path / "people.csv"
    path.write_text('name,note\n张三,"上海, 中国"\n李四,北京\n', encoding="utf-8")

    engine = DataEngine(
        EngineConfig(
            storage_mode="normal",
            relational=RelationalConfig(
                provider="mysql",
                user="unused",
                password="unused",
                database="unused",
            ),
            llm=LLMConfig(api_key="unused", model="unused"),
            embedding=EmbeddingConfig(model="unused"),
        )
    )
    parsed = await engine.parse(FileSource(path=str(path)))
    chunks = await engine.chunk(parsed)

    assert parsed.format == "markdown"
    assert parsed.metadata["original_format"] == "csv"
    assert parsed.metadata["normalized_format"] == "markdown"
    assert parsed.metadata["converter"] == "markitdown"
    tables = [block for block in parsed.blocks if block.block_type == "table"]
    assert tables
    assert all(table.metadata["source_format"] == "csv" for table in tables)
    assert any(chunk.chunk_type == "TABLE" for chunk in chunks.chunks)


@pytest.mark.skipif(
    importlib.util.find_spec("markitdown") is None, reason="tables extra not installed"
)
async def test_xlsx_sheets_become_separate_heading_scoped_tables(tmp_path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "workbook.xlsx"
    workbook = openpyxl.Workbook()
    first = workbook.active
    first.title = "North"
    first.append(["city", "sales"])
    first.append(["北京", 10])
    second = workbook.create_sheet("South")
    second.append(["city", "sales"])
    second.append(["深圳", 20])
    workbook.save(path)

    parsed = await ParseStage().run(FileSource(path=str(path)))
    tables = [block for block in parsed.blocks if block.block_type == "table"]

    assert parsed.metadata["original_format"] == "xlsx"
    assert len(tables) == 2
    assert [table.heading for table in tables] == ["North", "South"]
    assert all(table.metadata["source_format"] == "xlsx" for table in tables)


@pytest.mark.skipif(
    importlib.util.find_spec("markitdown") is None, reason="tables extra not installed"
)
async def test_csv_pipe_content_is_preserved(tmp_path) -> None:
    path = tmp_path / "edge.csv"
    path.write_text('name,note\nAda,"left|right"\n', encoding="utf-8")

    parsed = await ParseStage().run(FileSource(path=str(path)))

    # MarkItDown 0.1.8 escapes pipes; older versions produce a malformed table.
    assert "left|right" in parsed.body.replace(r"\|", "|")
    tables = [block for block in parsed.blocks if block.block_type == "table"]
    if tables:
        assert len(tables) == 1
        assert tables[0].metadata["column_count"] == 2
        assert tables[0].metadata["row_count"] == 1
        assert not parsed.warnings
    else:
        assert any(warning.startswith("table_column_mismatch:") for warning in parsed.warnings)


async def test_invalid_markitdown_table_safely_downgrades_without_losing_csv_data(
    monkeypatch,
    tmp_path,
) -> None:
    path = tmp_path / "edge.csv"
    path.write_text('name,note\nAda,"left|right"\n', encoding="utf-8")
    malformed = "| name | note |\n| --- | --- |\n| Ada | left|right |\n"

    async def convert(self, path, source_format):
        return ConvertedMarkdown(
            content=malformed,
            source_format=source_format,
            converter="markitdown",
            converter_version="test",
        )

    # Exercise the fallback even when the installed converter escapes pipes correctly.
    monkeypatch.setattr(MarkItDownConverter, "convert", convert)
    parsed = await ParseStage().run(FileSource(path=str(path)))

    assert not any(block.block_type == "table" for block in parsed.blocks)
    assert parsed.body == malformed
    assert any(warning.startswith("table_column_mismatch:") for warning in parsed.warnings)
