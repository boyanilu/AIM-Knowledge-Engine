from __future__ import annotations

from aimlab.sag.modules.load.chunking import (
    BlockType,
    InputDocument,
    PolicyBasedSourceChunkAssembler,
    SectionDraft,
)


class _CharacterEstimator:
    def estimate_tokens(self, text: str) -> int:
        return len(text)


def _assembler(max_tokens: int = 80) -> PolicyBasedSourceChunkAssembler:
    assembler = PolicyBasedSourceChunkAssembler(max_tokens)
    assembler.source_chunk_max_tokens = max_tokens
    assembler.token_estimator = _CharacterEstimator()
    return assembler


def _section(
    order: int,
    group: int,
    content: str,
    *,
    table: bool = False,
    role: str | None = None,
) -> SectionDraft:
    block_type = BlockType.TABLE if table else BlockType.TEXT
    metadata = {"block_id": f"block-{group}"}
    if table:
        metadata.update(
            {
                "assemble_policy": "table_with_header",
                "role": role,
                "row_index": 0 if role == "table_header" else order,
            }
        )
    return SectionDraft(
        order_index=order,
        render_group_index=group,
        heading="Table" if table else "Text",
        content=content,
        raw_content=content,
        section_type=block_type.value,
        metadata=metadata,
    )


def test_small_table_is_not_mixed_with_neighboring_text() -> None:
    sections = [
        _section(0, 1, "Before.\n"),
        _section(1, 2, "| A | B |\n| --- | --- |\n", table=True, role="table_header"),
        _section(2, 2, "| 1 | 2 |\n", table=True, role="table_row"),
        _section(3, 3, "After.\n"),
    ]

    chunks = _assembler(200).assemble_chunks(InputDocument(content=""), sections)

    assert [chunk.chunk_type for chunk in chunks] == ["TEXT", "TABLE", "TEXT"]
    assert chunks[1].section_order_indices == [1, 2]
    assert chunks[1].content.startswith("| A | B |")


def test_long_table_repeats_header_and_covers_each_row_once() -> None:
    header = _section(
        0,
        1,
        "| Name | Value |\n| --- | --- |\n",
        table=True,
        role="table_header",
    )
    rows = [
        _section(index, 1, f"| row-{index} | {'x' * 25} |\n", table=True, role="table_row")
        for index in range(1, 4)
    ]

    chunks = _assembler(75).assemble_chunks(InputDocument(content=""), [header, *rows])

    assert len(chunks) == 3
    assert all(chunk.content.startswith(header.content.strip()) for chunk in chunks)
    assert all(chunk.section_order_indices[0] == 0 for chunk in chunks)
    assert [index for chunk in chunks for index in chunk.section_order_indices[1:]] == [1, 2, 3]
    assert all(chunk.metadata["header_repeated"] is True for chunk in chunks)
    assert [chunk.metadata["row_start"] for chunk in chunks] == [1, 2, 3]


def test_oversized_row_is_kept_complete_and_marked() -> None:
    header = _section(
        0,
        1,
        "| A |\n| --- |\n",
        table=True,
        role="table_header",
    )
    row = _section(1, 1, f"| {'x' * 100} |\n", table=True, role="table_row")

    chunks = _assembler(64).assemble_chunks(InputDocument(content=""), [header, row])

    assert len(chunks) == 1
    assert chunks[0].metadata["oversized_row"] is True
    assert chunks[0].content.endswith(row.content.strip())
    assert chunks[0].section_order_indices == [0, 1]
