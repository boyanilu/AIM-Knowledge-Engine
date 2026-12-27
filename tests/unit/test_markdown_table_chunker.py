from __future__ import annotations

from aimlab.sag.modules.load.chunking import BlockType, MarkdownTableChunker, StructuredBlock


async def test_table_chunker_emits_reusable_header_and_complete_rows() -> None:
    raw = "| Name | Score |\n| --- | ---: |\n| Ada | 99 |\n| Lin | 98 |\n| Mo | 97 |\n"
    block = StructuredBlock(
        block_id="table-4",
        block_type=BlockType.TABLE,
        raw_content=raw,
        heading="Scores",
        start_index=120,
        end_index=120 + len(raw),
        metadata={"column_count": 2, "row_count": 3, "source_format": "xlsx"},
    )

    sections = await MarkdownTableChunker().build_sections(
        block,
        order_start=7,
        render_group_index=3,
    )

    assert [section.metadata["role"] for section in sections] == [
        "table_header",
        "table_row",
        "table_row",
        "table_row",
    ]
    assert [section.order_index for section in sections] == [7, 8, 9, 10]
    assert {section.render_group_index for section in sections} == {3}
    assert all(section.section_type == BlockType.TABLE.value for section in sections)
    assert sections[0].raw_content == "| Name | Score |\n| --- | ---: |\n"
    assert "".join(section.raw_content for section in sections) == raw
    assert sections[0].metadata["reference_key"] == "table-4:header"
    assert sections[-1].metadata["reference_key"] == "table-4:row:3"
    assert sections[0].metadata["start_index"] == 120
    assert sections[-1].metadata["end_index"] == 120 + len(raw)


async def test_table_chunker_does_not_emit_blank_data_row() -> None:
    raw = "| A | B |\n| --- | --- |\n\n"
    block = StructuredBlock(
        block_id="table-0",
        block_type=BlockType.TABLE,
        raw_content=raw,
        metadata={"column_count": 2, "row_count": 0},
    )

    sections = await MarkdownTableChunker().build_sections(block, 0, 1)

    assert len(sections) == 1
    assert sections[0].metadata["role"] == "table_header"
