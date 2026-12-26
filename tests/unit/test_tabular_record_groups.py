from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from openpyxl import Workbook

from aimlab.sag.pipeline import (
    ChunkOptions,
    ChunkStage,
    DocumentSource,
    FileSource,
    ParseStage,
    TextSource,
)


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
