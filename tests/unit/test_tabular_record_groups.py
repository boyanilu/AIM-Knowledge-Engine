from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from openpyxl import Workbook

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.core.storage.repositories.source_chunk_repository import (
    SourceChunkRepository,
    hydrate_table_locations,
)
from aimlab.sag.pipeline import (
    ChunkOptions,
    ChunkStage,
    DocumentSource,
    FileSource,
    ParseStage,
    SearchOptions,
    SearchRequest,
    SearchScope,
    SourceDescriptor,
    TextSource,
)
from aimlab.sag.readers import ContentQueries


def _rows() -> list[list[object]]:
    return [
        ["title", "", "", "", "", "", "", "", "", "", "", ""],
        ["", "windproof-60", "", "", "", "", "", "normal-60", "", "", "", ""],
        [
            "",
            "item",
            "standard",
            "qty",
            "price",
            "amount",
            "",
            "item",
            "standard",
            "qty",
            "price",
            "amount",
        ],
        ["", "cloth", "silver", 6.3, 2.25, 14.175, "", "cloth", "silver", 6.3, 2.25, 14.175],
        ["", "total", "", "", "", 63.14275, "", "total", "", "", "", 58.32275],
        ["", "windproof-56", "", "", "", "", "", "normal-56", "", "", "", ""],
        [
            "",
            "item",
            "standard",
            "qty",
            "price",
            "amount",
            "",
            "item",
            "standard",
            "qty",
            "price",
            "amount",
        ],
        ["", "cloth", "silver", 5.9, 2.25, 13.275, "", "cloth", "silver", 5.9, 2.25, 13.275],
        ["", "total", "", "", "", 58.55725, "", "total", "", "", "", 54.04725],
    ]


def _sheet_markdown(rows: list[list[object]] | None = None) -> str:
    values = rows or _rows()
    rendered = [[str(value) for value in row] for row in values]
    lines = ["| " + " | ".join(row) + " |" for row in rendered]
    separator = "| " + " | ".join("---" for _ in rendered[0]) + " |"
    return "## cost\n\n" + "\n".join((lines[0], separator, *lines[1:])) + "\n"


def _document_source(
    tmp_path: Path,
    *,
    rows: list[list[object]] | None = None,
    markdown: str | None = None,
) -> DocumentSource:
    values = rows or _rows()
    path = tmp_path / "costs.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "cost"
    for row_index, row in enumerate(values, start=1):
        for column_index, value in enumerate(row, start=1):
            cell = sheet.cell(row=row_index, column=column_index, value=value)
            if value in {63.14275, 58.32275, 58.55725, 54.04725}:
                cell.number_format = "0.0"
    workbook.save(path)
    return DocumentSource(
        content=markdown or _sheet_markdown(values),
        original_file=FileSource(path=str(path), format_hint="xlsx"),
        original_sha256=sha256(path.read_bytes()).hexdigest(),
    )


async def test_original_workbook_projects_isolated_chunks_with_provenance(
    tmp_path: Path,
) -> None:
    parsed = await ParseStage().run(_document_source(tmp_path))

    chunks = await ChunkStage().run(parsed, ChunkOptions(max_tokens=800))

    by_identity = {
        chunk.metadata["identity_value"]: chunk
        for chunk in chunks.chunks
        if chunk.metadata.get("record_group_id")
    }
    assert set(by_identity) == {"windproof-60", "normal-60", "windproof-56", "normal-56"}
    windproof_60 = by_identity["windproof-60"]
    assert "windproof-60" in windproof_60.content
    assert "63.1" in windproof_60.content
    assert "63.14275" not in windproof_60.content
    assert "58.32275" not in windproof_60.content
    assert "58.55725" not in windproof_60.content
    assert windproof_60.metadata["sheet_name"] == "cost"
    assert windproof_60.metadata["cell_range"] == {
        "row_start": 2,
        "row_end": 5,
        "column_start": 2,
        "column_end": 6,
    }
    assert "63.14275" in windproof_60.metadata["canonical_raw_content"]
    assert {
        "cell": "F5",
        "raw": "63.14275",
        "display": "63.1",
    } in windproof_60.metadata["numeric_evidence"]


async def test_identity_anchor_mismatch_drops_only_unverified_record(
    tmp_path: Path,
) -> None:
    markdown = _sheet_markdown().replace("windproof-60", "different-product", 1)
    parsed = await ParseStage().run(_document_source(tmp_path, markdown=markdown))

    chunks = await ChunkStage().run(parsed, ChunkOptions(max_tokens=800))

    identities = {
        chunk.metadata.get("identity_value")
        for chunk in chunks.chunks
        if chunk.metadata.get("record_group_id")
    }
    assert "windproof-60" not in identities
    assert {"normal-60", "windproof-56", "normal-56"}.issubset(identities)
    assert all("63.14275" not in chunk.content for chunk in chunks.chunks)


async def test_table_locations_survive_index_reopen_and_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vector = [1.0, 0.0] * 8
    config = EngineConfig(
        data_dir=str(tmp_path),
        storage_mode="normal",
        llm=LLMConfig(model="offline", api_key="unused"),
        embedding=EmbeddingConfig(model="offline", schema_dimensions=len(vector)),
    )
    engine = DataEngine(config, data_source_id="p", health_check=False)
    await engine.init_schema()
    async with engine:
        await engine.ensure_data_source("Local")
        monkeypatch.setattr(
            engine.resources.embedding,
            "batch_generate",
            AsyncMock(side_effect=lambda texts: [vector for _ in texts]),
        )
        chunks = await engine.chunk(await engine.parse(_document_source(tmp_path)))
        target = next(
            chunk
            for chunk in chunks.chunks
            if chunk.metadata.get("identity_value") == "windproof-60"
        )
        ref = await engine.index(
            chunks,
            SourceDescriptor(source_type="article", data_source_id="p", source_id="doc"),
        )
        chunk_id = ref.client_key_to_chunk_id[target.client_key]
    keys = ("record_group_id", "table_index", "cell_range", "sheet_name")
    expected = {key: target.metadata[key] for key in keys}
    async with DataEngine(config, data_source_id="p", health_check=False) as reopened:
        resources = reopened.resources
        monkeypatch.setattr(resources.embedding, "generate", AsyncMock(return_value=vector))
        repository = SourceChunkRepository(
            resources.vector, session_factory=resources.relational.session_factory()
        )
        (row,) = await repository.get_chunks_by_ids([chunk_id], include_vectors=False)
        assert row["extra_data"] == expected
        recall = await reopened.recall_vectors(vector, sources={"p": ("doc",)}, top_k=20)
        raw = next(hit for hit in recall.content if hit.id == chunk_id)
        assert raw.payload["extra_data"] == expected
        result = await reopened.search(
            SearchRequest(
                query="windproof-60",
                scope=SearchScope(data_source_ids=("p",), source_ids=("doc",)),
                options=SearchOptions(strategy="vector", return_type="chunk", top_k=20),
            )
        )
        hit = next(hit for hit in result.chunks if hit.id == chunk_id)
        assert hit.content == target.content
        assert {key: hit.metadata[key] for key in keys} == expected
        async with resources.relational.session_factory()() as session:
            reader = ContentQueries(session, {"p": ("doc",)})
            (literal,) = await reader.grep_with_locations("windproof-60", limit=1)
            assert literal.id == chunk_id
            assert literal.metadata == expected


async def test_table_locations_are_batched_and_bound_to_the_exact_source_and_generation() -> None:
    factory = MagicMock()
    session = factory.return_value.__aenter__.return_value
    base = {"source_id": "doc", "data_source_id": "p", "generation_id": "g", "chunk_id": "c"}
    text = {**base, "chunk_type": "TEXT"}
    assert await hydrate_table_locations([text], factory) == [text]
    factory.assert_not_called()
    table = {**base, "chunk_type": "TABLE"}
    rows = [
        table,
        {**table, "generation_id": None},
        {**table, "data_source_id": "other"},
        {**table, "source_id": "other"},
        {**table, "chunk_id": "legacy"},
    ]
    session.execute = AsyncMock(
        return_value=[
            ("c", "p", "doc", "g", {"table_index": 0, "display_rows": [["internal"]]}),
            ("legacy", "p", "doc", "g", {"chunk_type": "TABLE"}),
        ]
    )
    hydrated = await hydrate_table_locations(rows, factory)
    session.execute.assert_awaited_once()
    assert hydrated[0]["extra_data"] == {"table_index": 0}
    assert all("extra_data" not in row for row in hydrated[1:])


async def test_markdown_escaped_identity_still_aligns_with_workbook(tmp_path: Path) -> None:
    rows = _rows()
    rows[1][1] = "60*8K4.0-windproof"
    markdown = _sheet_markdown(rows).replace("60*8K4.0-windproof", r"60\*8K4.0-windproof")

    parsed = await ParseStage().run(_document_source(tmp_path, rows=rows, markdown=markdown))
    chunks = await ChunkStage().run(parsed, ChunkOptions(max_tokens=800))

    assert any(
        chunk.metadata.get("identity_value") == "60*8K4.0-windproof" for chunk in chunks.chunks
    )


async def test_markdown_without_original_keeps_existing_table_chunking() -> None:
    parsed = await ParseStage().run(TextSource(text=_sheet_markdown()))

    chunks = await ChunkStage().run(parsed, ChunkOptions(max_tokens=800))

    assert any(chunk.metadata.get("chunk_type") == "TABLE" for chunk in chunks.chunks)
    assert all("record_group_id" not in chunk.metadata for chunk in chunks.chunks)
    assert all("sheet_name" not in chunk.metadata for chunk in chunks.chunks)


@pytest.mark.parametrize("status", ["Open", "Done"])
async def test_repeated_values_do_not_hide_an_amount_column(tmp_path: Path, status: str) -> None:
    rows: list[list[object]] = [
        ["Dept", "Status", "Memo", "Amount"],
        ["Ops", "Done", "", 3100],
        ["Ops", status, "", 2200],
    ]
    markdown = _sheet_markdown(rows).replace("|  |", "| NaN |")
    parsed = await ParseStage().run(_document_source(tmp_path, rows=rows, markdown=markdown))
    assert parsed.table_structure is not None and not parsed.table_structure.groups
    chunks = await ChunkStage().run(parsed)
    (table,) = [chunk for chunk in chunks.chunks if chunk.chunk_type == "TABLE"]
    assert "3100" in table.content and "2200" in table.content
    assert table.metadata["sheet_name"] == "cost"
    assert table.metadata["table_index"] == 0
    assert table.metadata["cell_range"] == {
        "row_start": 1,
        "row_end": 3,
        "column_start": 1,
        "column_end": 4,
    }
    assert "record_group_id" not in table.metadata
    assert [ref.metadata["cell_range"]["row_start"] for ref in table.references] == [1, 2, 3]


async def test_split_flat_table_reports_the_original_rows_per_chunk(tmp_path: Path) -> None:
    rows: list[list[object]] = [["Dept", "Amount"], *[["Ops", 3000 + i] for i in range(12)]]
    parsed = await ParseStage().run(_document_source(tmp_path, rows=rows))
    chunks = await ChunkStage().run(parsed, ChunkOptions(max_tokens=32))
    tables = [chunk for chunk in chunks.chunks if chunk.chunk_type == "TABLE"]
    assert len(tables) > 1
    covered = []
    for table in tables:
        bounds = table.metadata["cell_range"]
        covered.extend(range(bounds["row_start"], bounds["row_end"] + 1))
        assert table.references[0].metadata["cell_range"]["row_start"] == 1
        assert table.references[-1].metadata["cell_range"]["row_end"] == bounds["row_end"]
    assert covered == list(range(1, len(rows) + 1))


@pytest.mark.parametrize(("converted", "aligned"), [("900.0", True), ("910", False)])
async def test_flat_table_requires_matching_numeric_values(
    tmp_path: Path, converted: str, aligned: bool
) -> None:
    rows: list[list[object]] = [["Project", "Amount"], ["R&D", 900]]
    markdown = _sheet_markdown(rows).replace("900", converted)
    parsed = await ParseStage().run(_document_source(tmp_path, rows=rows, markdown=markdown))
    chunks = await ChunkStage().run(parsed)
    assert any("cell_range" in chunk.metadata for chunk in chunks.chunks) is aligned


async def test_uncertain_wide_table_is_suppressed_from_numeric_evidence(
    tmp_path: Path,
) -> None:
    rows = [
        ["left-a", "left-b", "", "", "", "right-a", "right-b", "", ""],
        ["item", 1, "", "", "", "item", 2, "", ""],
    ]
    parsed = await ParseStage().run(_document_source(tmp_path, rows=rows))

    chunks = await ChunkStage().run(parsed, ChunkOptions(max_tokens=800))

    assert len(chunks.chunks) == 1
    assert "未生成数值检索证据" in chunks.chunks[0].content
    assert "| 1 |" not in chunks.chunks[0].content
    assert "| 2 |" not in chunks.chunks[0].content
