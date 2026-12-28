"""Elasticsearch filters shared by vector and image search."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from aimlab.sag.core.adapters.models import _PartitionGroups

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
    active = dict(pairs)
    if len(active) != len(pairs):
        # A custom snapshot with repeated sources needs the full disjunction.
        return None
    return _paired_terms(active, "source_id", "generation_id")


def partition_filter(partitions: _PartitionGroups) -> dict[str, Any] | None:
    """Check each generation's owner, then match its source once across all partitions."""
    sources: dict[str, str] = {}
    owners = []
    for branch in partitions:
        owner, pairs = branch.children
        generations = []
        for pair in pairs.children:
            source, generation = (term.value for term in pair.children)
            if sources.setdefault(generation, source) != source:
                # Shared generation IDs with different sources require per-partition checks.
                return None
            generations.append(generation)
        matches = [
            {"term": {"data_source_id": owner.value}},
            terms_filter("generation_id", generations),
        ]
        owners.append({"bool": {"filter": matches}})
    return {
        "bool": {
            "filter": [
                {"bool": {"should": owners, "minimum_should_match": 1}},
                _paired_terms(sources, "generation_id", "source_id"),
            ]
        }
    }


def _paired_terms(pairs: dict[str, str], left: str, right: str) -> dict[str, Any]:
    """Match a scalar key to its sole value using indexed terms.

    Number the distinct values. At each position the key and value must be in
    the same bucket. Matching every digit identifies exactly one value, even
    if many keys share it. Wider digits keep large request bodies smaller.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for key, value in pairs.items():
        groups[value].append(key)

    width = 6 if len(groups) > 4096 else 4
    clauses = []
    for shift in range(0, max(1, (len(groups) - 1).bit_length()), width):
        buckets: dict[int, list[str]] = defaultdict(list)
        for number, value in enumerate(groups):
            buckets[(number >> shift) & ((1 << width) - 1)].append(value)
        alternatives = []
        for ids in buckets.values():
            keys = [key for value in ids for key in groups[value]]
            matches = [terms_filter(left, keys), terms_filter(right, ids)]
            alternatives.append({"bool": {"filter": matches}})
        clauses.append({"bool": {"should": alternatives, "minimum_should_match": 1}})
    return {"bool": {"filter": clauses}}
