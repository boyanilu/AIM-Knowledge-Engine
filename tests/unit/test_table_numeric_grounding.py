from __future__ import annotations

from types import SimpleNamespace
from typing import cast

from aimlab.sag.db import SourceEvent
from aimlab.sag.modules.extract.grounding import retain_numerically_grounded_events


def _event(*, content: str, entity_description: str = "") -> SourceEvent:
    return cast(
        SourceEvent,
        SimpleNamespace(
            title="60寸防风双层成本",
            summary=content,
            content=content,
            extra_data={
                "raw_entities": {
                    "entities": [
                        {
                            "name": "目标产品",
                            "type": "产品",
                            "description": entity_description,
                        }
                    ]
                }
            },
        ),
    )


def test_rejects_amount_from_an_adjacent_record_group() -> None:
    valid = _event(content="总成本是63.142750元")
    wrong = _event(content="总成本是58.55725元")

    retained, rejected = retain_numerically_grounded_events(
        (valid, wrong),
        evidence_texts=("60寸防风双层，以上成本合计 63.14275",),
    )

    assert retained == (valid,)
    assert rejected == 1


def test_rejects_ungrounded_number_hidden_in_entity_metadata() -> None:
    event = _event(content="目标产品成本已核算", entity_description="金额58.55725元")

    retained, rejected = retain_numerically_grounded_events(
        (event,),
        evidence_texts=("60寸防风双层，以上成本合计 63.14275",),
    )

    assert retained == ()
    assert rejected == 1


def test_retains_explicit_decimal_display_rounding_from_the_same_record_group() -> None:
    event = _event(content="总成本是63.1元")

    retained, rejected = retain_numerically_grounded_events(
        (event,),
        evidence_texts=("60寸防风双层，以上成本合计 63.14275",),
    )

    assert retained == (event,)
    assert rejected == 0


def test_rejects_display_rounding_from_an_adjacent_record_group() -> None:
    event = _event(content="总成本是58.6元")

    retained, rejected = retain_numerically_grounded_events(
        (event,),
        evidence_texts=("60寸防风双层，以上成本合计 63.14275",),
    )

    assert retained == ()
    assert rejected == 1


def test_grounded_percentages_are_retained() -> None:
    event = _event(content="预计增长12.5%，属于模型推断")

    retained, rejected = retain_numerically_grounded_events(
        (event,),
        evidence_texts=("60寸防风双层，基线数据为12.5%",),
    )

    assert retained == (event,)
    assert rejected == 0
