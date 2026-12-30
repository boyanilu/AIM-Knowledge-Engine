"""Extraction parser boundary regressions."""

from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from aimlab.sag.db import Entity
from aimlab.sag.modules.extract.parser import EntityValueParser, ParseContext, ResultParser


def test_value_raw_accepts_numeric_llm_values_and_normalizes_unit() -> None:
    parser = object.__new__(ResultParser)

    assert parser._build_value_raw("Revenue", 12.5, "USD", "float") == "Revenue12.5USD"
    assert parser._build_value_raw("Revenue 12.5", 12.5, "USD", "float") == ("Revenue 12.5USD")
    assert parser._build_value_raw("Recorded", None, None, "float") == "Recorded"


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("1969kg", 1969),
        ("2000kg", 2000),
        ("2000.5kg", Decimal("2000.5")),
        ("2000 kg", 2000),
        ("2100kg", 2100),
    ],
)
def test_explicit_measurement_is_not_a_year(text, value):
    fields = EntityValueParser().parse_to_typed_fields(text, entity_type="metric")
    key = "int" if isinstance(value, int) else "float"
    assert fields["value_type"] == key
    assert fields[f"{key}_value"] == value
    assert fields["value_unit"] == "kg"
    assert fields["value_raw"] == text


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("2000年", datetime(2000, 1, 1)),
        ("2000年2月29日", datetime(2000, 2, 29)),
        ("2026-04-05", datetime(2026, 4, 5)),
    ],
)
def test_explicit_date_is_preserved(text, value):
    assert EntityValueParser().parse_to_typed_fields(text)["datetime_value"] == value


def test_bare_four_digit_quantity_respects_entity_type():
    parser = EntityValueParser()
    assert parser.parse_to_typed_fields("2000", entity_type="metric")["int_value"] == 2000
    assert parser.parse_to_typed_fields("2000", entity_type="date")["datetime_value"] == datetime(
        2000, 1, 1
    )


@pytest.mark.parametrize("text", ["2万元", "2 万元", "2　万元", "2 万 元", "二 万元", "20000元"])
def test_amount_converted_to_configured_unit_once(text):
    fields = EntityValueParser().parse_to_typed_fields(
        text, value_constraints={"type": "int", "unit": "万元"}
    )
    assert (fields["value_raw"], fields["int_value"], fields["value_unit"]) == (text, 2, "万元")


@pytest.mark.parametrize("text", ["2万元", "2 万元"])
def test_default_amount_still_scales_to_base_value(text):
    assert (
        EntityValueParser().parse_to_typed_fields(text, entity_type="metric")["int_value"] == 20000
    )


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("十", 10),
        *((f"十{digit}", value) for value, digit in enumerate("一二三四五六七八九", 11)),
        ("一十二", 12),
        ("二十", 20),
        ("一百一十二", 112),
        ("十二万", 120000),
        ("十二万三千", 123000),
        ("十二万三千四百五十六", 123456),
        ("一百零三", 103),
    ],
)
def test_chinese_tens_including_implicit_one(text, value):
    fields = EntityValueParser().parse_to_typed_fields(text, entity_type="metric")
    assert fields["int_value"] == value
    assert fields["value_raw"] == text


def test_event_temporal_fields_remain_empty_for_all_source_types() -> None:
    parser = object.__new__(ResultParser)
    raw_items = [
        {
            "title": "Temporal event",
            "content": "The source has its own timestamp.",
            "references": [1],
            "entities": [],
        }
    ]
    source_item = SimpleNamespace(
        id="source-item",
        timestamp=datetime(2026, 8, 28, 12, 0, tzinfo=UTC),
    )

    for source_type in ("ARTICLE", "CHAT", "RECORDING"):
        events = parser.parse_events(
            raw_items,
            [source_item],
            ParseContext(
                data_source_id="data-source",
                source_type=source_type,
                source_id="source",
                chunk_id="chunk",
            ),
        )

        assert len(events) == 1
        assert events[0].start_time is None
        assert events[0].end_time is None


@pytest.mark.parametrize("constraints", [None, {"type": "int"}])
@pytest.mark.parametrize("value", [-(1 << 63), -1, 0, 1, (1 << 63) - 1])
def test_entity_int64_inclusive_bounds(value, constraints, caplog) -> None:
    fields = EntityValueParser().parse_to_typed_fields(str(value), value_constraints=constraints)

    assert fields["value_type"] == "int"
    assert fields["int_value"] == value
    assert not caplog.records


@pytest.mark.parametrize(
    ("text", "constraints", "unit"),
    [
        (str(1 << 63), None, None),
        (str(-(1 << 63) - 1), None, None),
        (str(1 << 63), {"type": "int"}, None),
        (str(-(1 << 63) - 1), {"type": "int"}, None),
        ("9,223,372,036,854,775,808", None, None),
        ("9223372036854776吨", None, "吨"),
        ("-9223372036854776吨", {"type": "int"}, "吨"),
        ("9223372036854775808个件", {"unit": "件"}, "件"),
        ("-9223372036854775809个件", {"type": "int", "unit": "件"}, "件"),
        ("9.223372036854776e18", None, None),
        ("-1e19", None, None),
        ("9223372036854775808.0", None, None),
        ("九兆兆", None, None),
        ("九兆兆件", {"type": "int", "unit": "件"}, "件"),
        ("9" * 100, None, None),
    ],
)
def test_entity_int64_overflow_falls_back_to_text(text, constraints, unit, caplog) -> None:
    result = EntityValueParser().parse(text, value_constraints=constraints)

    assert result["type"] == "text"
    assert result["raw"] == result["value"] == text
    assert result["unit"] == unit
    assert len(caplog.records) == 1
    assert caplog.records[0].warning_code == "entity_int64_overflow"
    assert caplog.records[0].fallback_type == "text"
    assert text not in caplog.text


@pytest.mark.parametrize("sign", ["", "-", "+"])
@pytest.mark.parametrize("constraints", [None, {"type": "int"}, {"type": "float"}])
def test_numeric_conversion_overflow_preserves_text_and_unit(sign, constraints, caplog) -> None:
    text = sign + "9" * 310 + "克"
    fields = EntityValueParser().parse_to_typed_fields(text, value_constraints=constraints)

    assert fields["value_type"] == "text"
    assert fields["value_raw"] == text
    assert fields["value_unit"] == "克"
    assert fields["int_value"] is None
    assert fields["float_value"] is None
    assert len(caplog.records) == 1
    assert caplog.records[0].warning_code == "entity_numeric_conversion_overflow"
    assert caplog.records[0].fallback_type == "text"
    assert text not in caplog.text


@pytest.mark.parametrize("explicit_llm_type", [False, True])
@pytest.mark.parametrize("value", [str(1 << 63), 1 << 63, str(-(1 << 63) - 1)])
def test_entity_overflow_typed_fields_are_safe(value, explicit_llm_type) -> None:
    parser = object.__new__(ResultParser)
    parser.value_parser = EntityValueParser()
    data = {"type": "count", "name": str(value)}
    if explicit_llm_type:
        data.update(name="Count 1", value_type="int", value=value)

    fields = parser._parse_entity_value(data, SimpleNamespace(value_constraints={"type": "int"}))

    assert fields["value_type"] == "text"
    assert fields["value_raw"] == str(value)
    assert fields["int_value"] is None
    assert fields["float_value"] is None


@pytest.mark.parametrize("value", [0, (1 << 63) - 1, -(1 << 63)])
def test_llm_numeric_int_values_are_parsed(value) -> None:
    parser = object.__new__(ResultParser)
    parser.value_parser = EntityValueParser()
    fields = parser._parse_entity_value(
        {"type": "count", "name": "Count", "value_type": "int", "value": value},
        SimpleNamespace(value_constraints=None),
    )

    assert fields["value_type"] == "int"
    assert fields["int_value"] == value


def test_llm_text_value_preserves_entity_name_as_raw() -> None:
    parser = object.__new__(ResultParser)
    parser.value_parser = EntityValueParser()
    fields = parser._parse_entity_value(
        {"type": "organization", "name": "Acme Corporation", "value_type": "text", "value": "Acme"},
        SimpleNamespace(value_constraints=None),
    )

    assert fields["value_type"] == "text"
    assert fields["value_raw"] == "Acme Corporation"


def test_entity_overflow_does_not_abort_sqlite_transaction() -> None:
    """Exercise the production Entity mapping and LLM/name paths in one real transaction."""
    engine = create_engine("sqlite:///:memory:")
    try:
        Entity.__table__.create(engine)
        parser = object.__new__(ResultParser)
        parser.config = SimpleNamespace(data_source_id=str(uuid4()))
        parser.value_parser = EntityValueParser()
        entity_type = SimpleNamespace(id=str(uuid4()), value_constraints=None)
        data = [
            {"type": "count", "name": str((1 << 63) - 1)},
            {"type": "count", "name": str(-(1 << 63))},
            {"type": "count", "name": str(1 << 63)},
            {"type": "count", "name": "Overflow", "value_type": "int", "value": -(1 << 63) - 1},
            {"type": "count", "name": "42"},
            {"type": "count", "name": "-" + "9" * 310 + "克"},
            {
                "type": "count",
                "name": "Conversion overflow",
                "value_type": "int",
                "value": "9" * 310 + "克",
            },
        ]
        with Session(engine) as session, session.begin():
            session.add_all([parser._new_entity(item, item["name"], entity_type) for item in data])

        with Session(engine) as session:
            saved = {entity.name: entity for entity in session.scalars(select(Entity))}
            assert len(saved) == len(data)
            assert saved[str((1 << 63) - 1)].int_value == (1 << 63) - 1
            assert saved[str(-(1 << 63))].int_value == -(1 << 63)
            assert saved["42"].int_value == 42
            for name, raw in [
                (str(1 << 63), str(1 << 63)),
                ("Overflow", str(-(1 << 63) - 1)),
                ("-" + "9" * 310 + "克", "-" + "9" * 310 + "克"),
                ("Conversion overflow", "9" * 310 + "克"),
            ]:
                assert saved[name].value_type == "text"
                assert saved[name].value_raw == raw
                assert saved[name].int_value is None
            assert saved["Conversion overflow"].value_unit == "克"
    finally:
        engine.dispose()
