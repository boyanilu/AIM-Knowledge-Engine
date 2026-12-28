"""Production bounds for persisted record reads."""

from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateTable

from aimlab.sag._record_store import KnowledgeRecordStore
from aimlab.sag.db import (
    Article,
    Entity,
    EventEntity,
    SAGDataSourceManifest,
    SAGSourceManifest,
    SourceChunk,
    SourceEvent,
)
from aimlab.sag.exceptions import InvalidInputError


def _store() -> KnowledgeRecordStore:
    return KnowledgeRecordStore(
        session_factory=object(),
        repositories=object(),
        data_source_id="namespace",
    )


async def test_evidence_read_rejects_unbounded_chunk_and_event_requests() -> None:
    store = _store()

    with pytest.raises(InvalidInputError, match="chunk_ids exceeds maximum 200"):
        await store.read_evidence("source", tuple(f"chunk-{index}" for index in range(201)))
    with pytest.raises(InvalidInputError, match="max_events_per_chunk must be between 1 and 200"):
        await store.read_evidence("source", ("chunk",), max_events_per_chunk=201)


async def test_outline_and_graph_reads_reject_unbounded_requests() -> None:
    store = _store()

    with pytest.raises(InvalidInputError, match="limit must be between 1 and 200"):
        await store.read_outline("source", offset=0, limit=201)
    with pytest.raises(InvalidInputError, match="source_ids exceeds maximum 1000"):
        await store.read_graph(
            tuple(f"source-{index}" for index in range(1_001)),
            event_limit=300,
            entity_limit=300,
        )
    with pytest.raises(InvalidInputError, match="event_limit must be between 1 and 10000"):
        await store.read_graph(("source",), event_limit=10_001, entity_limit=300)
    with pytest.raises(InvalidInputError, match="entity_limit must be between 1 and 10000"):
        await store.read_graph(("source",), event_limit=300, entity_limit=10_001)


@pytest.fixture
async def records():
    db = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with db.begin() as connection:
            for model in (
                Article,
                SourceChunk,
                SourceEvent,
                EventEntity,
                Entity,
                SAGSourceManifest,
                SAGDataSourceManifest,
            ):
                await connection.execute(CreateTable(model.__table__))
        sessions = async_sessionmaker(db, expire_on_commit=False)
        async with sessions.begin() as session:
            session.add(Article(id="legacy", data_source_id="namespace", title="Legacy"))
            for source, generation in (("a", "g1"), ("b", "g2")):
                session.add(
                    SAGSourceManifest(
                        data_source_id="namespace",
                        source_id=source,
                        source_type="ARTICLE",
                        status="ready",
                        active_generation_id=generation,
                        operation_id="read",
                        fence_scope="test",
                        fence_token=1,
                    )
                )
            for source, generation, name in (
                ("legacy", None, "early"),
                ("a", "g1", "first"),
                ("b", "g2", "second"),
                ("a", "g2", "crossed"),
                ("b", None, "masked"),
                ("outside", None, "excluded"),
            ):
                fields = {
                    "data_source_id": "namespace",
                    "source_id": source,
                    "source_type": "ARTICLE",
                    "generation_id": generation,
                    "content": name,
                }
                session.add(SourceChunk(id=f"c-{name}", **fields))
                session.add(
                    SourceEvent(id=name, title=name, summary=name, chunk_id=f"c-{name}", **fields)
                )
        yield (
            KnowledgeRecordStore(
                session_factory=sessions, repositories=object(), data_source_id="namespace"
            ),
            sessions,
        )
    finally:
        await db.dispose()


async def test_interrupted_partition_delete_hides_unversioned_records(records):
    store, sessions = records
    assert await store.source_state("legacy") is not None
    assert await store.read_chunk("legacy", "c-early") is not None
    assert len(await store.read_evidence("legacy", ("c-early",))) == 1
    assert (await store.read_outline("legacy", offset=0, limit=5)).total == 1

    # The delete checkpoint is durable before physical cleanup starts.
    async with sessions.begin() as session:
        session.add(SAGDataSourceManifest(data_source_id="namespace", active=False))

    assert await store.source_state("legacy") is None
    assert await store.read_chunk("legacy", "c-early") is None
    assert await store.read_evidence("legacy", ("c-early",)) == ()
    assert (await store.read_outline("legacy", offset=0, limit=5)).total == 0
    graph = await store.read_graph(("legacy", "a"), event_limit=5, entity_limit=5)
    assert graph.total_events == 0
    assert graph.events == ()


async def test_graph_accepts_maximum_sources_and_preserves_generation_pairs(records):
    store, _ = records
    sources = ("a", "b", "legacy", *(f"filler-{i}" for i in range(997)))
    graph = await store.read_graph(sources, event_limit=5, entity_limit=5)
    assert graph.total_events == 3
    assert [event.id for event in graph.events] == ["first", "second", "early"]
