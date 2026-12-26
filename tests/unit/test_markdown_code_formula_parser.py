"""Markdown 代码块 / 公式块的结构识别与切块测试。"""

from __future__ import annotations

from aimlab.sag.modules.load.chunking import (
    BlockType,
    MarkdownBlockParser,
    MarkdownCodeChunker,
    MarkdownFormulaChunker,
    MarkdownInputNormalizer,
    StructuredBlock,
)
from aimlab.sag.pipeline import ChunkOptions, ChunkStage, ParseStage, SourceDescriptor, TextSource


def _parse(content: str):
    return MarkdownBlockParser().parse_blocks(MarkdownInputNormalizer().normalize(content))


def test_parser_emits_code_block_with_language() -> None:
    content = "前言\n\n```python\ndef f():\n    return 1\n```\n\n后记\n"
    blocks = _parse(content)

    assert [block.block_type for block in blocks] == [
        BlockType.TEXT,
        BlockType.CODE,
        BlockType.TEXT,
    ]
    code = blocks[1]
    assert code.metadata["language"] == "python"
    assert code.raw_content.startswith("```python")
    assert content[code.start_index : code.end_index] == code.raw_content


def test_parser_emits_formula_blocks_with_type() -> None:
    content = "前文\n\n$$E=mc^2$$\n\n中段\n\n\\[a+b\\]\n\n后文\n"
    blocks = _parse(content)

    assert [block.block_type for block in blocks] == [
        BlockType.TEXT,
        BlockType.FORMULA,
        BlockType.TEXT,
        BlockType.FORMULA,
        BlockType.TEXT,
    ]
    assert [
        block.metadata["formula_type"] for block in blocks if block.block_type == BlockType.FORMULA
    ] == ["double_dollar", "bracket_math"]


def test_parser_emits_latex_environment_formula() -> None:
    content = "前文\n\n\\begin{equation}\nE=mc^2\n\\end{equation}\n\n后文\n"
    blocks = _parse(content)

    assert [block.block_type for block in blocks] == [
        BlockType.TEXT,
        BlockType.FORMULA,
        BlockType.TEXT,
    ]
    assert blocks[1].metadata["formula_type"] == "latex_environment"


def test_parser_emits_tilde_fenced_code() -> None:
    content = "~~~python\ndef f():\n    return 1\n~~~\n"
    blocks = _parse(content)

    assert [block.block_type for block in blocks] == [BlockType.CODE]
    assert blocks[0].metadata["language"] == "python"


def test_parser_emits_indented_fenced_code() -> None:
    content = "  ```js\n  let a = 1;\n  ```\n"
    blocks = _parse(content)

    assert [block.block_type for block in blocks] == [BlockType.CODE]
    assert blocks[0].metadata["language"] == "js"


def test_code_and_formula_regions_are_excluded_from_each_other() -> None:
    content = "```text\n$$not_formula$$\n```\n$$real$$"
    blocks = _parse(content)

    # 代码块内的 $$...$$ 不作为 FORMULA，代码块外的才是。
    assert [block.block_type for block in blocks] == [BlockType.CODE, BlockType.FORMULA]


def test_stray_dollars_do_not_collapse_document() -> None:
    # 正文里散落的 $$（shell $$、价格）会与后面另一处 $$ 误配对，
    # 若成块会把中间整段正文（含标题）吞成一个原子 FORMULA 块。
    content = "$$ 是进程号\n\n# 标题一\n\n" + ("正文。" * 200) + "\n\n# 标题二\n\n结束 $$\n"
    blocks = _parse(content)

    assert all(block.block_type == BlockType.TEXT for block in blocks)
    assert {block.heading for block in blocks} == {"", "标题一", "标题二"}


def test_multiline_block_formula_is_still_recognized() -> None:
    content = "前文\n\n$$\n\\sum_{i=1}^n x_i\n$$\n\n后文\n"
    blocks = _parse(content)

    assert [block.block_type for block in blocks] == [
        BlockType.TEXT,
        BlockType.FORMULA,
        BlockType.TEXT,
    ]


async def test_code_chunker_keeps_whole_block() -> None:
    raw = "```python\ndef f():\n    return 1\n```\n"
    block = StructuredBlock(
        block_id="code-1",
        block_type=BlockType.CODE,
        raw_content=raw,
        heading="",
        metadata={"language": "python"},
    )

    sections = await MarkdownCodeChunker().build_sections(block, 0, 1)

    assert len(sections) == 1
    assert sections[0].content == raw
    assert sections[0].section_type == BlockType.CODE.value
    assert sections[0].metadata["language"] == "python"
    assert sections[0].metadata["render_format"] == "markdown_code"


async def test_formula_chunker_keeps_whole_block() -> None:
    raw = "$$E=mc^2$$\n"
    block = StructuredBlock(
        block_id="formula-2",
        block_type=BlockType.FORMULA,
        raw_content=raw,
        heading="",
        metadata={"formula_type": "double_dollar"},
    )

    sections = await MarkdownFormulaChunker().build_sections(block, 0, 1)

    assert len(sections) == 1
    assert sections[0].content == raw
    assert sections[0].section_type == BlockType.FORMULA.value
    assert sections[0].metadata["formula_type"] == "double_dollar"


_DOCUMENT = "# 示例\n说明文本。\n\n```python\ndef f():\n    return 1\n```\n\n$$E=mc^2$$\n\n结语。\n"


async def test_code_formula_pipeline_end_to_end() -> None:
    parsed = await ParseStage().run(
        TextSource(text=_DOCUMENT, descriptor=SourceDescriptor(source_type="text"))
    )
    chunks = await ChunkStage().run(parsed, ChunkOptions(max_tokens=64))

    assert [block.block_type for block in parsed.blocks] == [
        "text",
        "code",
        "text",
        "formula",
        "text",
    ]
    # 代码/公式作为原子 section 保留在 chunk 内，内容不被切开。
    all_content = "\n".join(chunk.content for chunk in chunks.chunks)
    assert "def f():" in all_content
    assert "$$E=mc^2$$" in all_content
    section_types = [section.section_type for chunk in chunks.chunks for section in chunk.sections]
    assert "CODE" in section_types
    assert "FORMULA" in section_types
