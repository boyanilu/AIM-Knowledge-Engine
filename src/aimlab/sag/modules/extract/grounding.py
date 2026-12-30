"""Fail-closed numeric grounding for caller-bounded spreadsheet records."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from typing import Any

from aimlab.sag.db import SourceEvent

_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_.])(?P<value>[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    # Keep product identifiers and dotted versions out of the numeric evidence.
    r"(?:%|mg|kg|g|t|lb|oz|ml|l|mm|cm|km|m[23]?|ms|s|min|h|hz|khz|mhz|ghz|"
    r"pa|kpa|mpa|w|kw|mw|kwh|v|ma|a|rpm|usd|cny|rmb|pcs|units?)?(?![A-Za-z0-9_]|\.\d)",
    re.IGNORECASE,
)


def retain_numerically_grounded_events(
    events: Iterable[SourceEvent],
    *,
    evidence_texts: Iterable[str],
    issue_counts: dict[str, int] | None = None,
) -> tuple[tuple[SourceEvent, ...], int]:
    """Keep events whose generated numbers all occur in the same record group."""

    evidence_numbers = set(_numbers("\n".join(evidence_texts)))
    ordered = list(events)
    retained: list[SourceEvent] = []
    rejected = 0
    for event in ordered:
        generated_texts = [
            str(value) for value in (event.title, event.summary, event.content) if value
        ]
        generated_texts.extend(_entity_strings(event.extra_data))
        if all(
            _is_grounded_number(number, evidence_numbers)
            for number in _numbers("\n".join(generated_texts))
        ):
            retained.append(event)
        else:
            rejected += 1
    if rejected:
        _rebuild_retained_tree(ordered, retained)
        if issue_counts is not None:
            code = "table_number_not_grounded"
            issue_counts[code] = issue_counts.get(code, 0) + rejected
    return tuple(retained), rejected


def _rebuild_retained_tree(ordered: list[SourceEvent], retained: list[SourceEvent]) -> None:
    """Parser output is parent-first. Carry the closest retained ancestor through gaps."""
    kept = {event.id for event in retained if getattr(event, "id", None)}
    nearest: dict[str, SourceEvent | None] = {}
    for event in ordered:
        if not getattr(event, "id", None):
            continue
        parent = nearest.get(event.parent_id) if event.parent_id else None
        if event.id not in kept:
            nearest[event.id] = parent
            continue
        nearest[event.id] = event
        event.parent_id = parent.id if parent is not None else None
        event.level = parent.level + 1 if parent is not None else 0
        # The nested snapshot must describe exactly the same surviving children.
        raw = (event.extra_data or {}).get("raw_data")
        if isinstance(raw, dict):
            raw["children"] = []
            if parent is not None:
                parent_raw = (parent.extra_data or {}).get("raw_data")
                if isinstance(parent_raw, dict):
                    parent_raw["children"].append(raw)


def _numbers(text: str) -> Iterator[Decimal]:
    # Decimal equality collapses 1.2 and 1.20. Check each displayed precision.
    for match in _NUMBER.finditer(text):
        yield Decimal(match["value"].replace(",", ""))


def _is_grounded_number(number: Decimal, evidence_numbers: set[Decimal]) -> bool:
    """Accept an exact value or its explicit decimal display rounding only."""

    if number in evidence_numbers:
        return True
    literal = number.as_tuple()
    exponent = literal.exponent
    if not isinstance(exponent, int) or exponent >= 0:
        return False
    with localcontext() as context:
        context.prec = max(context.prec, len(literal.digits))
        quantum = Decimal(1).scaleb(exponent)
        for evidence in evidence_numbers:
            try:
                if evidence.quantize(quantum, rounding=ROUND_HALF_UP) == number:
                    return True
            except InvalidOperation:
                continue
    return False


def _entity_strings(extra_data: Any) -> list[str]:
    if not isinstance(extra_data, dict):
        return []
    raw_entities = extra_data.get("raw_entities")
    if not isinstance(raw_entities, dict):
        return []
    entities = raw_entities.get("entities")
    if not isinstance(entities, list):
        return []
    return [
        value
        for entity in entities
        if isinstance(entity, dict)
        for value in entity.values()
        if isinstance(value, str)
    ]


__all__ = ["retain_numerically_grounded_events"]
