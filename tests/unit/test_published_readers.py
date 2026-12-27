"""Exercise the public read API on a real database with overlapping input IDs."""

from datetime import datetime

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateTable

from aimlab.sag.db.models import (
    Article,
    Entity,
    EventEntity,
    SAGDataSourceManifest,
    SAGSourceManifest,
    SourceChunk,
    SourceEvent,
)
from aimlab.sag.exceptions import InvalidInputError
from aimlab.sag.readers import ContentQueries, EventQueries, GraphQueries


@pytest.fixture
async def session():
    db = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with db.begin() as connection:
            for model in (
                SourceEvent,
                Entity,
                EventEntity,
                SourceChunk,
                Article,
                SAGDataSourceManifest,
                SAGSourceManifest,
            ):
                await connection.execute(CreateTable(model.__table__))
        async with async_sessionmaker(db, expire_on_commit=False)() as s:
            s.add_all(
                [
                    SAGDataSourceManifest(data_source_id="parked", active=False),
                    SAGSourceManifest(
                        data_source_id="a",
                        source_id="doc",
                        source_type="ARTICLE",
                        status="ready",
                        active_generation_id="g2",
                        operation_id="read",
                        fence_scope="test",
                        fence_token=1,
                    ),
                    Article(
                        id="doc",
                        data_source_id="a",
                        title="Document",
                        content="pending",
                        extra_data={"sag_pipeline": {"generation_id": "g1"}},
                    ),
                    Entity(
                        id="entity",
                        name="Topic",
                        normalized_name="topic",
                        type="topic",
                        entity_type_id="type",
                        data_source_id="a",
                    ),
                ]
            )
            for index, (partition, doc, generation, name) in enumerate(
                (
                    ("a", "doc", "g1", "stale"),
                    ("a", "doc", None, "masked"),
                    ("a", "doc", "g2", "head"),
                    ("a", "doc", "g2", "tail"),
                    ("a", "doc", "g2", "deleted"),
                    ("a", "other", "pending", "orphan"),
                    ("b", "other", None, "legacy"),
                    ("b", "doc", None, "different"),
                    ("parked", "doc", None, "parked"),
                )
            ):
                fields = {
                    "data_source_id": partition,
                    "source_id": doc,
                    "source_type": "ARTICLE",
                    "generation_id": generation,
                    "rank": index,
                }
                s.add(SourceChunk(id=f"c-{name}", content=f"100%_ {name}", **fields))
                s.add(
                    SourceEvent(
                        id=name,
                        title=name,
                        summary=name,
                        content=name,
                        chunk_id=f"c-{name}",
                        start_time=datetime(2024, 1, 1),
                        status="DELETED" if name == "deleted" else "COMPLETED",
                        **fields,
                    )
                )
                s.add(EventEntity(id=f"link-{name}", entity_id="entity", event_id=name, weight=1))
            await s.commit()
            yield s
    finally:
        await db.dispose()


async def test_readers_enforce_partition_input_pairs_before_ranking(session):
    sources = {"a": ["doc", "other"], "b": ["other"], "parked": ["doc"]}
    content = ContentQueries(session, sources)
    graph = GraphQueries(session, sources)
    # Changes to the caller's allowlist must not expand an in-flight read.
    sources["b"].append("doc")
    hits = await content.grep("100%_", limit=8)
    assert {item.id for item in hits} == {"c-head", "c-tail", "c-deleted", "c-legacy"}
    assert await content.grep("100_X", limit=8) == []
    assert await content.chunk("c-stale") is None
    assert await content.article("doc") is None
    assert [
        row.id
        for row in await graph.candidates(
            chunks={"a": ["c-head"]},
            events={"a": ["stale"], "b": ["different"]},
            limit=1,
            per_chunk=1,
        )
    ] == ["head"]
    assert [
        row.event_id
        for row in await graph.associations(
            ["stale", "legacy", "deleted", "head", "parked"],
            limit=5,
        )
    ] == ["head"]
    assert (await graph.entities(limit=1))[0].heat == 2
    assert {row.title for row in await graph.context("entity", limit=8)} == {"head", "tail"}
    assert await ContentQueries(session, {"b": ()}).headings(limit=1) == []
    assert await EventQueries(session, {}).event("head") is None
    assert await EventQueries(session, {"A": ("doc",)}).event("head") is None
    assert await EventQueries(session, {"a": ("doc ",)}).event("head") is None
    assert await EventQueries(session, {"a": ("doc",)}).event("head ") is None
    with pytest.raises(InvalidInputError):
        ContentQueries(session, {"a": "doc"})


async def test_reads_follow_publication_changes_without_reviving_tombstones(session):
    scope = {"a": ("doc",)}
    events, content = EventQueries(session, scope), ContentQueries(session, scope)
    assert await events.event("deleted") is None
    assert (await events.overview(buckets=3, categories=2)).event_count == 2
    assert (await session.get(SourceEvent, "deleted")).status == "DELETED"
    manifest = await session.get(SAGSourceManifest, ("a", "doc"))
    manifest.active_generation_id = "g1"
    await session.commit()
    assert await content.chunk("c-head") is None
    assert await content.article("doc") == "pending"
    assert (await events.event("stale")).title == "stale"
    manifest.status = "deleted"
    await session.commit()
    assert await content.article("doc") is None
    assert await events.entity("entity") is None
    assert await events.event("masked") is None


async def test_timeline_and_neighbors_count_only_visible_pairs(session):
    events = EventQueries(session, {"a": None})
    as_of = datetime(2099, 1, 1)
    stats = await events.overview(buckets=4, categories=2)
    assert (stats.event_count, stats.entity_count, stats.relation_count) == (2, 1, 2)
    assert sum(b.count for b in stats.time_buckets) == 2
    head = await events.timeline(as_of=as_of, limit=1)
    assert (head.rows[0].id, head.total, head.first_ordinal, head.has_more) == ("head", 2, 0, True)
    tail = await events.timeline(as_of=as_of, limit=1, boundary=(head.rows[0].rank, "head"))
    assert (tail.rows[0].id, tail.first_ordinal, tail.has_more) == ("tail", 1, False)
    links = await events.entity_links(["stale", "head", "legacy"], as_of=as_of, per_event=1)
    assert [(link.event_id, link.entity_id) for link in links] == [("head", "entity")]
    total, rows = await events.events_for_entity("entity", as_of=as_of, limit=1)
    assert total == 2 and len(rows) == 1
    assert await events.entity_event_counts(["entity"], as_of=as_of) == {"entity": 2}
