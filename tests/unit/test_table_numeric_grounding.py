from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from aimlab.sag.db import SourceEvent
from aimlab.sag.modules.extract.artifacts import CanonicalExtractionOutput, ExtractionPassArtifact
from aimlab.sag.modules.extract.grounding import retain_numerically_grounded_events
from aimlab.sag.modules.extract.parser import ParseContext, ResultParser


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


@pytest.mark.parametrize(
    ("evidence", "accepted", "rejected"),
    [
        ("12 units", "Quantity: 12.", "Quantity: 99."),
        ("12kg", "Weight: 12 kg", "Weight: 99kg"),
        ("12.50 kg", "Weight: 12.5kg.", "Weight: 12.6kg."),
        ("1.24", "1.2", "1.20"),
        ("1.24", "1.24", "1.2 or 1.20"),
        ("1.96", "2.0", "2"),
        ("1.25", "1.3", "1.2"),
        ("-1.249", "-1.2", "-1.3"),
        (
            "12345678901234567890123456789.25",
            "12345678901234567890123456789.3",
            "12345678901234567890123456789.2",
        ),
        ("12", "Version 1.2.3, SKU A99, 99ABC", "SKU A99 weighs 99g"),
    ],
)
def test_numbers_respect_measurement_boundaries_and_display_precision(evidence, accepted, rejected):
    valid = _event(content=accepted)
    kept, count = retain_numerically_grounded_events(
        [valid, _event(content=rejected)], evidence_texts=[f"60寸，{evidence}"]
    )
    assert kept == (valid,)
    assert count == 1


@pytest.mark.parametrize("reuse", [False, True])
def test_table_filter_promotes_supported_descendants_and_rebuilds_raw_tree(reuse):
    def event(title, quantity, *children):
        return {
            "reason": "audit marker",
            "title": title,
            "content": f"Quantity: {quantity} units",
            "references": [1],
            "children": list(children),
        }

    raw = event("drop", 99, event("root", 12, event("drop", 99, event("leaf", 12))))
    parser = object.__new__(ResultParser)
    context = ParseContext("dataset", "ARTICLE", "source", "chunk")
    items = [SimpleNamespace(id="section", content="Quantity: 12 units")]
    counts = {}
    if reuse:
        output = CanonicalExtractionOutput.from_validated({"data": {"items": [raw]}})
        artifact = ExtractionPassArtifact(output=output, ordinals=(1,))
        events = parser.bind_artifact(
            [artifact], items, context, ground_tables=True, issue_counts=counts
        )
    else:
        events, rejected = retain_numerically_grounded_events(
            parser.parse_events([raw], items, context),
            evidence_texts=[items[0].content],
            issue_counts=counts,
        )
        assert rejected == 2

    root, leaf = events
    assert counts == {"table_number_not_grounded": 2}
    assert (root.title, root.parent_id, root.level) == ("root", None, 0)
    assert (leaf.title, leaf.parent_id, leaf.level) == ("leaf", root.id, 1)
    assert root.extra_data["raw_data"]["children"] == [leaf.extra_data["raw_data"]]
    assert "audit marker" not in str(root.extra_data)
    assert raw["children"][0]["children"][0]["reason"] == "audit marker"
