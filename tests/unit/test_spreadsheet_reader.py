from __future__ import annotations

from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import pytest
from openpyxl import Workbook as OpenpyxlWorkbook

from aimlab.sag.pipeline import SourceReadError
from aimlab.sag.pipeline.spreadsheets import infer_table_structure, read_workbook


def _write_xlsx(path: Path) -> None:
    workbook = OpenpyxlWorkbook()
    sheet = workbook.active
    sheet.title = "双层成本"
    sheet.cell(row=4, column=5, value="60*8K4.0防风210银胶接边双层")
    total = sheet.cell(row=28, column=6, value=63.14275)
    total.number_format = "0.0"
    workbook.save(path)


def test_read_workbook_preserves_raw_and_display_values(tmp_path: Path) -> None:
    path = tmp_path / "costs.xlsx"
    _write_xlsx(path)

    workbook = read_workbook(
        path,
        expected_sha256=sha256(path.read_bytes()).hexdigest(),
    )

    assert workbook.sheets[0].name == "双层成本"
    assert workbook.sheets[0].cell(row=4, column=5).raw_value == ("60*8K4.0防风210银胶接边双层")
    total = workbook.sheets[0].cell(row=28, column=6)
    assert total.raw_value == Decimal("63.14275")
    assert total.display_value == "63.1"


@pytest.mark.parametrize(
    ("value", "number_format", "expected_display"),
    [
        (10, "General", "10"),
        (20, "General", "20"),
        (100, "General", "100"),
        (-20, "General", "-20"),
        (0, "General", "0"),
        (10.0, "General", "10"),
        (10.5, "General", "10.5"),
        (-10.5, "General", "-10.5"),
        (0.01, "General", "0.01"),
        (10, "0", "10"),
        (10, "0.00", "10.00"),
        (10.126, "0.00", "10.13"),
    ],
)
def test_read_workbook_preserves_numeric_display(
    tmp_path: Path, value: int | float, number_format: str, expected_display: str
) -> None:
    path = tmp_path / "numbers.xlsx"
    original = OpenpyxlWorkbook()
    cell = original.active.cell(row=1, column=1, value=value)
    cell.number_format = number_format
    original.save(path)
    digest = sha256(path.read_bytes()).hexdigest()

    workbook = read_workbook(path, expected_sha256=digest)

    parsed = workbook.sheets[0].cell(row=1, column=1)
    assert parsed.raw_value == Decimal(str(value))
    assert parsed.display_value == expected_display
    assert workbook.sha256 == digest == sha256(path.read_bytes()).hexdigest()


def test_inferred_record_groups_preserve_workbook_numeric_display(tmp_path: Path) -> None:
    path = tmp_path / "records.xlsx"
    original = OpenpyxlWorkbook()
    for row in (
        ("产品A", None),
        ("项目", "金额"),
        ("材料", 10),
        ("以上成本合计", 100),
        ("产品B", None),
        ("项目", "金额"),
        ("材料", 20),
        ("以上成本合计", -20),
    ):
        original.active.append(row)
    original.save(path)
    workbook = read_workbook(path, expected_sha256=sha256(path.read_bytes()).hexdigest())

    structure = infer_table_structure(workbook, markdown_sha256="0" * 64)

    assert [group.metadata["display_rows"] for group in structure.groups] == [
        [["产品A", ""], ["项目", "金额"], ["材料", "10"], ["以上成本合计", "100"]],
        [["产品B", ""], ["项目", "金额"], ["材料", "20"], ["以上成本合计", "-20"]],
    ]


def test_read_workbook_rejects_original_digest_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "costs.xlsx"
    _write_xlsx(path)

    with pytest.raises(SourceReadError) as raised:
        read_workbook(path, expected_sha256="0" * 64)

    assert raised.value.code == "original_digest_mismatch"


def test_read_workbook_rejects_unsupported_original_format(tmp_path: Path) -> None:
    path = tmp_path / "costs.csv"
    path.write_text("product,total\nwindproof,63.1\n", encoding="utf-8")

    with pytest.raises(SourceReadError) as raised:
        read_workbook(path, expected_sha256=sha256(path.read_bytes()).hexdigest())

    assert raised.value.code == "spreadsheet_format_unsupported"
