"""Markdown 文本切分的受保护片段防切测试。

受保护片段（链接、行内代码、行内公式）是强语义单元，切分时不得
从中间切开：任何 section 若包含片段前缀，就必须包含完整片段。
"""

from __future__ import annotations

from aimlab.sag.modules.load.chunking import BlockType, MarkdownTextChunker, StructuredBlock


async def _contents(raw: str, section_max_tokens: int) -> list[str]:
    chunker = MarkdownTextChunker(section_max_tokens=section_max_tokens)
    block = StructuredBlock(
        block_id="text-0",
        block_type=BlockType.TEXT,
        raw_content=raw,
        heading="",
    )
    drafts = await chunker.build_sections(block, order_start=0, render_group_index=1)
    return [draft.content for draft in drafts]


def _assert_no_partial(contents: list[str], prefix: str, full: str) -> None:
    for content in contents:
        if prefix in content:
            assert full in content, f"受保护片段被切开: {content!r}"


async def test_inline_link_is_never_split() -> None:
    link = "[官方文档](https://example.com/very/long/path)"
    raw = f"请参阅 {link} 了解详情。" * 20
    contents = await _contents(raw, section_max_tokens=10)
    _assert_no_partial(contents, "[官方文档](https://example.com", link)
    assert any(link in content for content in contents)


async def test_inline_code_is_never_split() -> None:
    code = "`def f(x): return x * 2`"
    raw = f"调用 {code} 即可。" * 20
    contents = await _contents(raw, section_max_tokens=10)
    _assert_no_partial(contents, "`def f", code)
    assert any(code in content for content in contents)


async def test_inline_dollar_math_is_never_split() -> None:
    math = "$E=mc^2$"
    raw = f"公式 {math} 验证。" * 20
    contents = await _contents(raw, section_max_tokens=6)
    _assert_no_partial(contents, "$E=mc", math)
    assert any(math in content for content in contents)


async def test_block_formula_never_forced_split() -> None:
    formula = "$$E=mc^2 \\quad \\int_0^1 x\\,dx$$"
    raw = f"如下所示：{formula}，这是完整推导。" * 10
    contents = await _contents(raw, section_max_tokens=5)
    _assert_no_partial(contents, "$$E=mc", formula)
    assert any(formula in content for content in contents)


async def test_stray_dollar_does_not_block_splitting() -> None:
    # 两个孤立 $（价格场景）跨度很大，不应被当作行内公式而阻塞切分。
    raw = "价格 $99 之后还有很长文本。" * 40
    contents = await _contents(raw, section_max_tokens=10)

    assert len(contents) > 3
    assert max(len(content) for content in contents) <= 200


async def test_stray_block_dollars_do_not_block_splitting() -> None:
    # 块级 $$ 模式同样会误配对（shell $$、价格），不得突破尺寸上限。
    raw = "报价 $$100 起。" + ("后续说明文本。" * 200) + "另一处 $$200 结束。"
    contents = await _contents(raw, section_max_tokens=32)

    assert max(len(content) for content in contents) <= 200
    assert "".join(contents) == raw


async def test_oversized_protected_span_does_not_break_size_bound() -> None:
    # 超长链接不应让 _force_split 产出无上限的块。
    raw = "前置" + "[t](https://e.com/" + "a" * 3000 + ")" + "后置"
    contents = await _contents(raw, section_max_tokens=32)

    assert max(len(content) for content in contents) <= 300
    assert "".join(contents) == raw


async def test_ordered_list_marker_is_not_a_delimiter() -> None:
    # "1. " 的句点+空格与英文句末分隔符同形，但序号必须与条目正文留在一起。
    raw = (
        "1. 李明负责在周五前补齐内置提示词的 minimal 合同测试。\n"
        "2. 王芳负责输出 LLM 端点故障演练报告，截止下周三。\n"
        "3. 张伟负责把本次决策写入周报，今日完成。\n"
    )
    contents = await _contents(raw, section_max_tokens=200)

    assert contents == [
        "1. 李明负责在周五前补齐内置提示词的 minimal 合同测试。\n",
        "2. 王芳负责输出 LLM 端点故障演练报告，截止下周三。\n",
        "3. 张伟负责把本次决策写入周报，今日完成。\n",
    ]
    assert "".join(contents) == raw


async def test_multi_digit_and_indented_list_markers_are_preserved() -> None:
    # 多位数序号与缩进列表同样不得在序号后切开。
    raw = "10. 第十项内容。\n  11. 缩进的第十一项。\n"
    contents = await _contents(raw, section_max_tokens=200)

    assert contents == ["10. 第十项内容。\n", "  11. 缩进的第十一项。\n"]


async def test_sentence_period_still_splits() -> None:
    # 序号豁免不得波及正常英文句末分隔：句子之间仍按 ". " 切开。
    raw = "This is sentence one. This is sentence two. And three.\n"
    contents = await _contents(raw, section_max_tokens=200)

    assert contents == [
        "This is sentence one. ",
        "This is sentence two. ",
        "And three.\n",
    ]


async def test_version_like_number_after_text_still_splits() -> None:
    # 行内（非行首）的 "数字. " 不是列表序号，保持原有切分行为。
    raw = "参见附录 A. 后续说明文本。\n"
    contents = await _contents(raw, section_max_tokens=200)

    assert "".join(contents) == raw
