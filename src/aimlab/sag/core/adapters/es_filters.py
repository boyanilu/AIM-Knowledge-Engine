"""Elasticsearch filters shared by vector and image search."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

# The default index.max_terms_count applies to each individual terms query.
_MAX_TERMS = 65_536


def terms_filter(field: str, values: Sequence[Any]) -> dict[str, Any]:
    if len(values) <= _MAX_TERMS:
        return {"terms": {field: list(values)}}
    chunks = [
        {"terms": {field: list(values[i : i + _MAX_TERMS])}}
        for i in range(0, len(values), _MAX_TERMS)
    ]
    return {"bool": {"should": chunks, "minimum_should_match": 1}}


def generation_filter(pairs: Sequence[tuple[str, str]]) -> dict[str, Any] | None:
    """Match scalar IDs using indexed terms, without scripts or a clause per row.

    Each source has one active generation. Number the distinct generations and
    check one hexadecimal digit at a time. At each position both IDs must be
    in the same bucket. Matching every digit identifies exactly one generation,
    even if many sources share it. Each digit costs at most 16 alternatives.
    """
    if len(dict(pairs)) != len(pairs):
        # A custom snapshot with repeated sources needs the full disjunction.
        return None
    sources: dict[str, list[str]] = defaultdict(list)
    for source, generation in pairs:
        sources[generation].append(source)

    clauses = []
    for shift in range(0, max(1, (len(sources) - 1).bit_length()), 4):
        buckets: dict[int, list[str]] = defaultdict(list)
        for number, generation in enumerate(sources):
            buckets[(number >> shift) & 15].append(generation)
        alternatives = []
        for ids in buckets.values():
            keys = [key for generation in ids for key in sources[generation]]
            matches = [terms_filter("source_id", keys), terms_filter("generation_id", ids)]
            alternatives.append({"bool": {"filter": matches}})
        clauses.append({"bool": {"should": alternatives, "minimum_should_match": 1}})
    return {"bool": {"filter": clauses}}
