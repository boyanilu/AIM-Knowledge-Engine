from __future__ import annotations

from aimlab.sag.modules.load.chunking import BlockType, MarkdownBlockParser, MarkdownInputNormalizer


def _parse(content: str):
    return MarkdownBlockParser().parse_blocks(MarkdownInputNormalizer().normalize(content))


def test_parser_emits_text_table_text_with_exact_offsets() -> None:
    table = "| Name | Value |\n| :--- | ---: |\n| Alpha | 1 |\n| Beta | 2 |\n"
    content = f"# Report\nBefore.\n\n{table}\nAfter.\n"

    blocks = _parse(content)

    assert [block.block_type for block in blocks] == [
        BlockType.TEXT,
        BlockType.TABLE,
        BlockType.TEXT,
    ]
    parsed_table = blocks[1]
    assert parsed_table.raw_content == table
    assert content[parsed_table.start_index : parsed_table.end_index] == table
    assert parsed_table.heading == "Report"
    assert parsed_table.metadata == {
        "table_format": "markdown",
        "header_line_count": 2,
        "row_count": 2,
        "column_count": 2,
        "source_format": "markdown",
    }


def test_parser_ignores_table_syntax_inside_fenced_code() -> None:
    content = "```markdown\n| A | B |\n| --- | --- |\n| 1 | 2 |\n```\n"

    blocks = _parse(content)

    # fenced code 整体识别为 CODE 块，内部的表格语法不拆出 TABLE 块。
    assert blocks
    assert [block.block_type for block in blocks] == [BlockType.CODE]
    assert blocks[0].metadata.get("language") == "markdown"


def test_parser_downgrades_invalid_separator_to_text() -> None:
    content = "| A | B |\n| -- | nope |\n| 1 | 2 |\n"

    blocks = _parse(content)

    assert len(blocks) == 1
    assert blocks[0].block_type == BlockType.TEXT
    assert blocks[0].raw_content == content


def test_parser_counts_escaped_and_inline_code_pipes_as_cell_content() -> None:
    content = "| Expression | Value |\n| --- | --- |\n| A \\| B | `left | right` |\n"

    blocks = _parse(content)

    assert len(blocks) == 1
    assert blocks[0].block_type == BlockType.TABLE
    assert blocks[0].metadata["column_count"] == 2
    assert blocks[0].metadata["row_count"] == 1


def test_parser_downgrades_whole_table_when_a_pipe_changes_column_count() -> None:
    content = "| Name | Note |\n| --- | --- |\n| Ada | left|right |\n"
    doc = MarkdownInputNormalizer().normalize(content)

    blocks = MarkdownBlockParser().parse_blocks(doc)

    assert len(blocks) == 1
    assert blocks[0].block_type == BlockType.TEXT
    assert blocks[0].raw_content == content
    assert doc.metadata["parse_warnings"] == ["table_column_mismatch:3"]


def test_parser_does_not_merge_back_to_back_tables() -> None:
    content = "| A |\n| --- |\n| 1 |\n| C |\n| --- |\n| 2 |\n"

    blocks = _parse(content)

    assert [block.block_type for block in blocks] == [BlockType.TABLE, BlockType.TABLE]
    assert [block.metadata["row_count"] for block in blocks] == [1, 1]
    assert [block.metadata["column_count"] for block in blocks] == [1, 1]
    assert content[blocks[0].start_index : blocks[0].end_index] == ("| A |\n| --- |\n| 1 |\n")
    assert content[blocks[1].start_index : blocks[1].end_index] == ("| C |\n| --- |\n| 2 |\n")


def test_parser_does_not_absorb_pipe_containing_prose_as_table_row() -> None:
    content = "| A | B |\n| --- | --- |\n| 1 | 2 |\nnote: a | b\n"

    blocks = _parse(content)

    assert [block.block_type for block in blocks] == [BlockType.TABLE, BlockType.TEXT]
    assert blocks[0].metadata["row_count"] == 1
    assert blocks[1].raw_content.strip() == "note: a | b"
