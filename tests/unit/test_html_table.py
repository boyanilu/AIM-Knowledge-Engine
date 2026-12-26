"""HTML 表格能力测试：_HTMLToMarkdown 保留表格 + 结构块识别 + chunker。"""

from __future__ import annotations

from aimlab.sag.modules.load.chunking import (
    BlockType,
    InputDocument,
    MarkdownArticleSectionBuilder,
    MarkdownBlockParser,
    MarkdownInputNormalizer,
    MarkdownSourceChunkAssembler,
    MarkdownTableChunker,
    StructuredBlock,
)
from aimlab.sag.modules.load.chunking.tokenizer import TokenizerTokenEstimator
from aimlab.sag.pipeline.parse import _HTMLToMarkdown


def _to_markdown(html: str) -> str:
    parser = _HTMLToMarkdown()
    parser.feed(html)
    return parser.text()


def test_html_to_markdown_keeps_table_as_gfm() -> None:
    html = (
        "<h2>成绩</h2>"
        "<table><tr><th>Name</th><th>Score</th></tr>"
        "<tr><td>Ada</td><td>99</td></tr></table>"
        "<p>结束</p>"
    )
    md = _to_markdown(html)

    assert "| Name | Score |" in md
    assert "| --- | --- |" in md
    assert "| Ada | 99 |" in md


def test_converted_table_is_parsed_as_table_block() -> None:
    html = "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>"
    md = _to_markdown(html)

    blocks = MarkdownBlockParser().parse_blocks(MarkdownInputNormalizer().normalize(md))

    assert [block.block_type for block in blocks] == [BlockType.TABLE]


def test_inline_html_table_is_converted_to_gfm_table_block() -> None:
    raw = "<table><tr><td>a</td><td>b</td></tr></table>"

    blocks = MarkdownBlockParser().parse_blocks(MarkdownInputNormalizer().normalize(raw))

    assert len(blocks) == 1
    assert blocks[0].block_type == BlockType.TABLE
    # 内嵌 <table> 转成 GFM 后走行级切块，与 .html 输入路径一致。
    assert blocks[0].metadata["table_format"] == "markdown"
    assert blocks[0].metadata["converted_from"] == "html"
    assert blocks[0].raw_content == "| a | b |\n| --- | --- |"
    # start/end 仍指向原始 HTML 区间，保留溯源。
    assert raw[blocks[0].start_index : blocks[0].end_index] == raw


def test_unclosed_inline_table_does_not_swallow_prose() -> None:
    # 非贪婪匹配会够到后一张表的 </table>，把中间正文吞成一个原子块。
    raw = (
        "<table>\n<tr><td>a</td></tr>\n\npara text here\n\n<table>\n<tr><td>b</td></tr>\n</table>\n"
    )

    blocks = MarkdownBlockParser().parse_blocks(MarkdownInputNormalizer().normalize(raw))

    assert all(block.block_type == BlockType.TEXT for block in blocks)
    assert "para text here" in "".join(block.raw_content for block in blocks)


async def test_html_table_chunker_splits_rows() -> None:
    raw = "| a | b |\n| --- | --- |\n| 1 | 2 |\n"
    block = StructuredBlock(
        block_id="table-0",
        block_type=BlockType.TABLE,
        raw_content=raw,
        metadata={"table_format": "markdown", "converted_from": "html", "column_count": 2},
    )

    sections = await MarkdownTableChunker().build_sections(block, 0, 1)

    assert [section.metadata["role"] for section in sections] == ["table_header", "table_row"]
    assert sections[0].metadata["render_format"] == "markdown_table"


def test_nested_table_does_not_drop_outer_rows() -> None:
    html = (
        "<table><tr><td>a</td><td><table><tr><td>x</td></tr></table></td></tr>"
        "<tr><td>b</td><td>c</td></tr></table>"
    )
    md = _to_markdown(html)

    assert "a" in md and "b" in md and "c" in md and "x" in md


def test_malformed_table_does_not_swallow_following_text() -> None:
    html = "<table><tr><td>a</table><p>after</p>"
    md = _to_markdown(html)

    assert "a" in md
    assert "after" in md


def test_unclosed_table_keeps_cells_and_following_text() -> None:
    # 截断的页面（含 max_chars 截断）没有 </table>，不得丢表格与后文。
    html = "<p>before</p><table><tr><td>A</td><td>B</td></tr>"
    md = _to_markdown(html)

    assert "before" in md
    assert "| A | B |" in md


def test_optional_end_tags_keep_every_cell() -> None:
    # </td> / </tr> 在 HTML5 里可省略，爬虫与导出工具普遍省略。
    html = "<table><tr><td>a<td>b<tr><td>c<td>d</table><p>after</p>"
    md = _to_markdown(html)

    assert "| a | b |" in md
    assert "| c | d |" in md
    assert "after" in md


def test_tbody_without_end_tags_keeps_cells() -> None:
    html = "<table><tbody><tr><td>1<td>2</tbody></table>"
    md = _to_markdown(html)

    assert "| 1 | 2 |" in md


def test_block_tags_inside_cell_keep_word_boundary() -> None:
    html = "<table><tr><td>a<br>b</td><td><p>one</p><p>two</p></td></tr></table>"
    md = _to_markdown(html)

    # 不得粘成 "ab" / "onetwo"，否则污染下游 embedding。
    assert "a b" in md
    assert "one two" in md


def test_formula_inside_html_table_keeps_table_whole() -> None:
    raw = "<table>\n<tr><td>\n$$E=mc^2$$\n</td></tr>\n</table>"
    blocks = MarkdownBlockParser().parse_blocks(MarkdownInputNormalizer().normalize(raw))

    assert [block.block_type for block in blocks] == [BlockType.TABLE]
    assert blocks[0].metadata["converted_from"] == "html"


async def test_large_inline_html_table_respects_max_tokens() -> None:
    rows = "".join(f"<tr><td>r{i}</td><td>value {i} description</td></tr>" for i in range(200))
    raw = f"<table><tr><th>k</th><th>v</th></tr>{rows}</table>"
    doc = InputDocument(content=raw, is_markdown=True, metadata={})
    blocks = MarkdownBlockParser().parse_blocks(MarkdownInputNormalizer().normalize(raw))
    sections = await MarkdownArticleSectionBuilder(section_max_tokens=100).build_sections(
        doc, blocks
    )
    chunks = MarkdownSourceChunkAssembler(source_chunk_max_tokens=400).assemble_chunks(
        doc, sections
    )

    estimator = TokenizerTokenEstimator()
    assert len(chunks) > 1
    for chunk in chunks:
        assert estimator.estimate_tokens(chunk.content) <= 400
