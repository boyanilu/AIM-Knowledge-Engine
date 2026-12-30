from __future__ import annotations

from decimal import Decimal

from aimlab.sag.pipeline.spreadsheets import (
    Workbook,
    WorkbookCell,
    WorkbookSheet,
    infer_table_structure,
)


def _workbook(name: str, rows: tuple[tuple[object, ...], ...]) -> Workbook:
    width = max((len(row) for row in rows), default=0)
    cells = tuple(
        tuple(
            WorkbookCell(
                row=row_index,
                column=column_index,
                raw_value=(Decimal(str(value)) if isinstance(value, int | float) else value),
                display_value="" if value is None else str(value),
            )
            for column_index, value in enumerate(row + (None,) * (width - len(row)), start=1)
        )
        for row_index, row in enumerate(rows, start=1)
    )
    return Workbook(sha256="1" * 64, sheets=(WorkbookSheet(name=name, rows=cells),))


def test_flat_row_table_stays_on_existing_chunking_path() -> None:
    structure = infer_table_structure(
        _workbook(
            "报价",
            (
                ("规格", "材料", "单价", "备注"),
                ("60寸", "银胶", 58.3, ""),
            ),
        ),
        markdown_sha256="0" * 64,
    )

    assert structure.groups == ()
    assert structure.suppressed_table_indices == ()


def test_wide_unreliable_matrix_is_suppressed() -> None:
    structure = infer_table_structure(
        _workbook(
            "复杂成本",
            (
                ("左字段一", "左字段二", "", "", "", "右字段一", "右字段二", "", ""),
                ("项目", 1, "", "", "", "项目", 2, "", ""),
            ),
        ),
        markdown_sha256="0" * 64,
    )

    assert structure.groups == ()
    assert structure.suppressed_table_indices == (0,)


def test_repeated_band_with_body_must_cover_all_business_cells() -> None:
    structure = infer_table_structure(
        _workbook(
            "Costs",
            (
                ("Dept", "Status", "", "Amount"),
                ("Item", 1, "", 3100),
                ("Dept", "Status", "", "Amount"),
                ("Item", 2, "", 2200),
            ),
        ),
        markdown_sha256="0" * 64,
    )
    assert structure.groups == ()
    assert structure.suppressed_table_indices == ()


def test_wide_flat_table_with_repeated_business_bands_is_not_suppressed() -> None:
    structure = infer_table_structure(
        _workbook(
            "Invoices",
            (
                ("Dept", "Status", "Memo", "Team", "State", "Remark", "ID", "Amount"),
                ("Ops", "Done", "", "A", "OK", "", 1, 3100),
                ("Ops", "Done", "", "A", "OK", "", 2, 2200),
            ),
        ),
        markdown_sha256="0" * 64,
    )
    assert structure.groups == ()
    assert structure.suppressed_table_indices == ()


def test_vertical_records_do_not_require_blank_separator() -> None:
    structure = infer_table_structure(
        _workbook(
            "连续成本记录",
            (
                ("产品A", ""),
                ("项目", "金额"),
                ("材料", 10),
                ("以上成本合计", 10),
                ("产品B", ""),
                ("项目", "金额"),
                ("材料", 20),
                ("以上成本合计", 20),
            ),
        ),
        markdown_sha256="0" * 64,
    )

    assert [group.metadata["identity_value"] for group in structure.groups] == [
        "产品A",
        "产品B",
    ]
    assert [
        (group.cell_range.row_start, group.cell_range.row_end) for group in structure.groups
    ] == [(1, 4), (5, 8)]


def test_side_by_side_records_have_stable_non_overlapping_ranges() -> None:
    rows = (
        ("", "产品A", "", "", "", "", "", "产品B", "", "", "", ""),
        ("", "项目", "标准", "用量", "单价", "金额", "", "项目", "标准", "用量", "单价", "金额"),
        ("", "材料", "银胶", 6.3, 2.25, 14.175, "", "材料", "银胶", 6.3, 2.25, 14.175),
        ("", "以上成本合计", "", "", "", 63.14275, "", "以上成本合计", "", "", "", 58.32275),
    )

    first = infer_table_structure(_workbook("双层成本", rows), markdown_sha256="0" * 64)
    second = infer_table_structure(_workbook("双层成本", rows), markdown_sha256="0" * 64)

    assert [group.record_group_id for group in first.groups] == [
        group.record_group_id for group in second.groups
    ]
    assert [
        (
            group.cell_range.row_start,
            group.cell_range.row_end,
            group.cell_range.column_start,
            group.cell_range.column_end,
        )
        for group in first.groups
    ] == [(1, 4, 2, 6), (1, 4, 8, 12)]
