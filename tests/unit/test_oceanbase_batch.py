"""Concurrent entity full-text queries must retain each reader's exact scope."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.exc import SQLAlchemyError

from aimlab.sag.core.adapters.defaults import OceanBaseVectorStoreAdapter
from aimlab.sag.core.storage.oceanbase_store import OceanBaseVectorStore
from aimlab.sag.storage import (
    Filter,
    OceanBaseConnectionConfig,
    VectorQuery,
    batch_oceanbase_entity_queries,
)


def _store(**changes):
    connection = OceanBaseConnectionConfig(user="test", password="local", database="test")
    raw = OceanBaseVectorStore(
        runtime=SimpleNamespace(config=connection.model_copy(update=changes))
    )
    raw.fulltext = SimpleNamespace(unavailable_reason=None)
    raw._ready_tables.add("entity_vectors")
    raw.search = AsyncMock(return_value={"hits": []})
    adapter = OceanBaseVectorStoreAdapter()
    adapter._client = raw
    return adapter, raw


def _request(source):
    return VectorQuery(
        text="Oil ZX-150",
        text_fields=("normalized_name^3", "name^2"),
        filters=Filter.one_of("data_source_id", [source]),
        limit=2,
    )


async def test_scope_joins_distinct_readers_without_crossing_binary_partition_boundaries():
    first, raw = _store()
    second, other = _store()
    raw._scalar_columns = AsyncMock(return_value=["id", "data_source_id", "name"])
    raw._engine = MagicMock()
    conn = raw._engine.return_value.connect.return_value.__aenter__.return_value
    conn.execute = AsyncMock(
        return_value=[
            SimpleNamespace(_mapping={"id": key, "data_source_id": sid, "_score": score})
            for key, sid, score in [("x", "A", 6), ("y", "A", 6), ("z", "a ", 2)]
        ]
    )
    with batch_oceanbase_entity_queries(concurrency=2):
        hits, others = await asyncio.gather(
            first.query("entity_vectors", _request("A")),
            second.query("entity_vectors", _request("a ")),
        )
    assert [(h.id, h.score) for h in hits] == [("x", 6), ("y", 6)]
    assert [(h.id, h.score) for h in others] == [("z", 2)]
    raw.search.assert_not_awaited()
    other.search.assert_not_awaited()
    conn.execute.assert_awaited_once()
    stmt, params = conn.execute.await_args.args
    sql = str(stmt)
    assert sql.count("BINARY `data_source_id` IN (:f1, :f2)") == 2
    assert "PARTITION BY partition_id ORDER BY _score DESC, matched_id ASC" in sql
    assert "ranked.hit_rank <= 2" in sql and "LIMIT" not in sql
    assert sql.count("REGEXP :words") == 2 and "Oil" not in sql
    assert params["f1"] == "A" and params["f2"] == "a "
    assert params["boost_0"] == 3 and params["boost_1"] == 2


async def test_only_equivalent_single_partition_queries_share_an_active_scope():
    reader, raw = _store()
    raw.entity_matches_by_source = AsyncMock(side_effect=AssertionError)
    another, _ = _store(password="different")
    a, b = _request("a"), _request("b")
    await reader.query("entity_vectors", a)
    other = Filter.eq("source_id", "limited")
    variants = [
        replace(b, filters=Filter.all(b.filters, other)),
        replace(b, filters=Filter.one_of("data_source_id", ["b", "c"])),
        replace(b, filters=None),
        replace(b, include_vectors=True),
        replace(b, text="different"),
        replace(b, limit=1),
        replace(b, text_fields=("name",)),
    ]
    with batch_oceanbase_entity_queries(concurrency=4):
        await asyncio.gather(
            reader.query("entity_vectors", a),
            reader.query("entity_vectors", a),
            another.query("entity_vectors", b),
            *(reader.query("entity_vectors", x) for x in variants),
        )
        with batch_oceanbase_entity_queries(concurrency=2):
            nested = asyncio.create_task(reader.query("entity_vectors", b))
        await asyncio.gather(reader.query("entity_vectors", a), nested)
    assert raw.search.await_count == len(variants) + 5
    raw.entity_matches_by_source.assert_not_awaited()


async def test_driver_error_retries_original_filters_and_leaves_no_cached_results():
    reader, raw = _store()
    raw.entity_matches_by_source = AsyncMock(side_effect=SQLAlchemyError("query failed"))
    with batch_oceanbase_entity_queries(concurrency=2):
        for _ in range(2):
            assert await asyncio.gather(
                *(reader.query("entity_vectors", _request(s)) for s in ("a", "b"))
            ) == [[], []]
    assert raw.entity_matches_by_source.await_count == 2
    assert sorted(
        call.kwargs["query"]["bool"]["filter"][0]["terms"]["data_source_id"]
        for call in raw.search.await_args_list
    ) == [["a"], ["a"], ["b"], ["b"]]


@pytest.mark.parametrize("cancel_leader", [True, False])
async def test_cancelling_one_reader_does_not_cancel_its_sibling(cancel_leader):
    reader, raw = _store()
    started = asyncio.Event()
    finish = asyncio.Event()

    async def query(*_):
        started.set()
        await finish.wait()
        return {"a": [{"id": "available", "_score": 4}], "b": []}

    raw.entity_matches_by_source = query
    with batch_oceanbase_entity_queries(concurrency=2):
        tasks = [
            asyncio.create_task(reader.query("entity_vectors", _request(s))) for s in ("a", "b")
        ]
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            victim, sibling = tasks if cancel_leader else tasks[::-1]
            victim.cancel()
            with pytest.raises(asyncio.CancelledError):
                await victim
            finish.set()
            assert [hit.id for hit in await sibling] == ([] if cancel_leader else ["available"])
            assert raw.search.await_count == int(cancel_leader)
        finally:
            finish.set()
            await asyncio.gather(*tasks, return_exceptions=True)
