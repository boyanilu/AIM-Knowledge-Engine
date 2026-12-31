"""Relational and vector recall must honor a large, captured manifest snapshot."""

import sqlite3
from dataclasses import replace

import pytest
from sqlalchemy import create_engine, insert, select
from sqlalchemy.schema import CreateTable

from aimlab.sag.core.adapters.defaults import _backend_filter
from aimlab.sag.core.adapters.models import Filter
from aimlab.sag.core.storage.lancedb_store import LanceDBStore
from aimlab.sag.core.storage.repositories.search_scope import (
    ActiveGeneration,
    ActiveGenerationScope,
    RepositorySearchScope,
    active_generation_vector_filter,
    apply_active_generation_scope,
    reset_active_generation_scope,
    set_active_generation_scope,
    source_event_scope_predicate,
)
from aimlab.sag.db.models import SourceEvent


def test_dm_binds_the_published_pairs_and_triples_as_distinct_snapshots():
    import json

    active = tuple(ActiveGeneration("p", f"input '{i}", "rev") for i in range(12000))
    managed = tuple((g.data_source_id, g.source_id) for g in active)
    scope = ActiveGenerationScope(("p",), active, managed, sql_dialect="dm")
    token = set_active_generation_scope(scope)
    try:
        compiled = apply_active_generation_scope(select(SourceEvent.id), SourceEvent).compile()
    finally:
        reset_active_generation_scope(token)
    assert str(compiled).count("JSON_TABLE") == 2
    assert "input " not in str(compiled) and len(str(compiled)) < 2048
    pairs, triples = [
        json.loads(val) for key, val in compiled.params.items() if key.startswith("snapshot")
    ]
    assert len(pairs) == len(triples) == len(active)
    assert pairs[-1] == ["p", "input '11999"]
    assert triples[-1] == [*pairs[-1], "rev"]


def test_large_snapshot_keeps_a_rewritable_filter_tree_for_custom_adapters():
    def copy(node):
        return replace(node, children=tuple(copy(child) for child in node.children))

    active = tuple(ActiveGeneration("p", str(i), str(i)) for i in range(257))
    expression = active_generation_vector_filter(ActiveGenerationScope(("p",), active))
    assert copy(expression) == expression


def test_elasticsearch_negates_the_union_of_all_managed_ids():
    managed = [str(i) for i in range(65_537)]
    expression = Filter.negate(Filter.one_of("source_id", managed))
    query = _backend_filter(expression, provider="es")
    [negated] = query["bool"]["must_not"]
    groups = negated["bool"]["should"]
    assert negated["bool"]["minimum_should_match"] == 1
    assert all(len(item["terms"]["source_id"]) <= 65_536 for item in groups)
    assert [key for item in groups for key in item["terms"]["source_id"]] == managed


@pytest.mark.parametrize(
    ("count", "per_partition", "budget"), [(1, 100, 100), (100, 2, 800), (100, 120, 800)]
)
def test_es_bounds_clauses_across_all_partitions_before_ranking(count, per_partition, budget):
    partitions = tuple(f"p{i}" for i in range(count))
    active = tuple(
        ActiveGeneration(owner, f"s{i}", f"{owner}-{i}")
        for owner in partitions
        for i in range(per_partition)
    )
    snapshot = ActiveGenerationScope(
        partitions, active, tuple((g.data_source_id, g.source_id) for g in active)
    )
    query = _backend_filter(active_generation_vector_filter(snapshot), provider="es")

    def leaf_count(node):
        if "bool" not in node:
            return 1
        return sum(
            leaf_count(child)
            for key in ("filter", "should", "must_not")
            for child in node["bool"].get(key, ())
        )

    # Group medium lists too. Small ES nodes allow just 1,024 clauses in total.
    assert leaf_count(query) < budget


def test_large_generation_snapshot_preserves_pairs_and_unmanaged_inputs():
    generations = (
        ActiveGeneration("a", "doc's", "one"),
        ActiveGeneration("a", "left\x00right", "two"),
        ActiveGeneration("b", "doc's", "two"),
        ActiveGeneration("b", "other", "three"),
        ActiveGeneration("off", "doc's", "two"),
        *(ActiveGeneration("a", str(i), f"g{i}") for i in range(1_000)),
    )
    snapshot = ActiveGenerationScope(
        data_source_ids=("a", "b", "off"),
        inactive_data_source_ids=("off",),
        generations=generations,
        managed_sources=tuple((g.data_source_id, g.source_id) for g in generations)
        + (("a", "removed"),),
    )
    rows = [
        ("published", "a", "doc's", "one"),
        ("embedded", "a", "left\x00right", "two"),
        ("hidden", "a", "left\x00right", None),
        ("last", "a", "999", "g999"),
        ("wrong-source", "b", "other", "two"),
        ("other-partition", "b", "doc's", "two"),
        ("stale", "a", "doc's", "two"),
        ("unpublished", "a", "future", "one"),
        ("masked", "b", "doc's", None),
        ("deleted", "a", "removed", None),
        ("legacy", "b", "removed", None),
        ("inactive", "off", "doc's", "two"),
        ("inactive-legacy", "off", "old", None),
    ]
    with create_engine("sqlite:///:memory:").begin() as db:
        db.execute(CreateTable(SourceEvent.__table__))
        db.execute(
            insert(SourceEvent),
            [
                {
                    "id": key,
                    "data_source_id": partition,
                    "source_id": source,
                    "generation_id": generation,
                    "source_type": "ARTICLE",
                    "title": key,
                    "summary": "",
                    "content": "",
                }
                for key, partition, source, generation in rows
            ],
        )
        db.connection.driver_connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)

        def visible(scope, allowlist=None):
            token = set_active_generation_scope(scope)
            try:
                statement = select(SourceEvent.id)
                if allowlist is None:
                    query = apply_active_generation_scope(statement, SourceEvent)
                else:
                    query = source_event_scope_predicate(statement, SourceEvent, allowlist)
                return set(db.scalars(query))
            finally:
                reset_active_generation_scope(token)

        assert visible(snapshot) == {"published", "embedded", "last", "other-partition", "legacy"}
        assert visible(ActiveGenerationScope(data_source_ids=())) == set()
        assert visible(ActiveGenerationScope(data_source_ids=("b",))) == {"legacy", "masked"}
        scope = RepositorySearchScope(
            data_source_ids=("a", *(f"p{i}" for i in range(99))),
            source_ids=("left\x00right", *(str(i) for i in range(999))),
        )
        assert visible(snapshot, scope) == {"embedded"}


async def test_lance_large_manifest_filters_exact_pairs_before_ranking(tmp_path):
    hidden = "__sag_no_visible_generation__"
    active = (
        ActiveGeneration("a", "A:图'", "v:1"),
        ActiveGeneration("b", "A:图'", "v:2"),
        *(ActiveGeneration("a", str(i), f"g{i}") for i in range(12_000)),
    )
    snapshot = ActiveGenerationScope(
        ("a", "b"), active, tuple((g.data_source_id, g.source_id) for g in active)
    )
    filters = _backend_filter(active_generation_vector_filter(snapshot), provider="lancedb")
    rows = [
        ("current", "a", "A:图'", "v:1", [0.8, 0.6]),
        ("crossed", "a", "A:图'", "v:2", [1.0, 0.0]),
        ("ambiguous", "a", "A", "图':v:1", [1.0, 0.0]),
        ("missing", "a", "3", None, [1.0, 0.0]),
        ("legacy", "b", "3", None, [0.8, 0.6]),
        ("deleted", hidden, "old", None, [1.0, 0.0]),
    ]
    store = LanceDBStore(str(tmp_path))
    try:
        await store.bulk_index(
            "source_chunks",
            [
                {
                    "id": key,
                    "data_source_id": partition,
                    "source_id": source,
                    "generation_id": generation,
                    "content_vector": vector,
                }
                for key, partition, source, generation, vector in rows
            ],
        )
        hits = await store.vector_search(
            index="source_chunks",
            field="content_vector",
            vector=[1.0, 0.0],
            size=2,
            filter_query=filters,
        )
        assert {hit["id"] for hit in hits} == {"current", "legacy"}
        inactive = ActiveGenerationScope((hidden,), inactive_data_source_ids=(hidden,))
        assert not await store.vector_search(
            index="source_chunks",
            field="content_vector",
            vector=[1.0, 0.0],
            size=1,
            filter_query=_backend_filter(
                active_generation_vector_filter(inactive), provider="lancedb"
            ),
        )
    finally:
        await store.close()
