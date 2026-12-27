"""Rebuild, count and verification follow one set of publication predicates."""

from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from aimlab.sag.db.models import (
    Entity,
    EventEntity,
    SAGDataSourceManifest,
    SAGSourceManifest,
    SourceChunk,
    SourceEvent,
)
from aimlab.sag.db.schema import create_missing_relation_tables
from aimlab.sag.exceptions import StorageError
from aimlab.sag.vector_rebuild import VectorRebuildReader, vector_count


@pytest.fixture
async def sessions():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        await create_missing_relation_tables(engine, "normal")
        factory = async_sessionmaker(engine)
        async with factory.begin() as session:
            session.add(
                SAGSourceManifest(
                    data_source_id="owner",
                    source_id="doc",
                    source_type="ARTICLE",
                    active_generation_id="active",
                    operation_id="op",
                    fence_scope="doc",
                    fence_token=1,
                    status="ready",
                )
            )
            for key, owner, document, generation in (
                ("a", "owner", "doc", "active"),
                ("b", "owner", "legacy", None),
                ("c", "owner", "doc", "stale"),
                ("d", "owner", "doc", None),
                ("e", "other", "legacy", None),
                ("f", "owner", "outside", None),
            ):
                session.add(
                    SourceChunk(
                        id=key,
                        data_source_id=owner,
                        source_type="ARTICLE",
                        source_id=document,
                        generation_id=generation,
                        content=key,
                    )
                )
            for key, generation, status in (
                ("live", "active", "OPEN"),
                ("old", "stale", "OPEN"),
                ("deleted", "active", "DELETED"),
            ):
                session.add(
                    SourceEvent(
                        id=key,
                        source_id="doc",
                        source_type="ARTICLE",
                        data_source_id="owner",
                        generation_id=generation,
                        title="Rotor",
                        summary="Summary",
                        content="Body",
                        status=status,
                        keywords=["RPM"],
                        references=["a"],
                        extra_data={"tags": ["sensor"]},
                    )
                )
                session.add(
                    Entity(
                        id=f"entity-{key}",
                        data_source_id="owner",
                        entity_type_id="topic",
                        type="topic",
                        name="Speed",
                        normalized_name=f"speed-{key}",
                    )
                )
                session.add(EventEntity(id=f"link-{key}", event_id=key, entity_id=f"entity-{key}"))
        yield factory
    finally:
        await engine.dispose()


async def test_published_reader_uses_visible_rows_and_resume_keys(sessions):
    reader = VectorRebuildReader(sessions, "owner", document_ids=["doc", "legacy"])
    counts = await reader.counts()
    assert counts == {"chunks": 2, "events": 1, "entities": 1, "event_entities": 1}
    assert vector_count(counts) == 8
    assert reader.checkpoint_key("chunks") == "source_chunk"
    assert [[row.id for row in page] async for page in reader.batches("chunks", batch_size=1)] == [
        ["a"],
        ["b"],
    ]
    assert [row.id async for page in reader.batches("chunks", after="a") for row in page] == ["b"]
    [event] = [row async for page in reader.batches("events") for row in page]
    assert event.payload["entity_ids"] == ["entity-live"]
    assert event.payload["entity_types"] == ["topic"]
    assert event.payload["reference"] == {"ids": ["a"]}
    assert event.payload["keywords"] == {"extracted": ["RPM"]}
    assert event.payload["tags"] == ["sensor"]
    [link] = [row async for page in reader.batches("event_entities") for row in page]
    assert (link.event_title, link.entity_name, link.payload["generation_id"]) == (
        "Rotor",
        "Speed",
        "active",
    )

    empty = VectorRebuildReader(sessions, "owner", document_ids=[])
    assert vector_count(await empty.counts()) == 0
    many = VectorRebuildReader(
        sessions, "owner", document_ids=["doc", "legacy'", *map(str, range(1200))]
    )
    assert (await many.counts())["chunks"] == 1
    async with sessions.begin() as session:
        session.add(SAGDataSourceManifest(data_source_id="owner", active=False))
    assert vector_count(await reader.counts()) == 0


async def test_candidate_verification_checks_each_returned_record(sessions):
    reader = VectorRebuildReader(sessions, "owner", document_ids=["legacy"])
    row = {"id": "b", "data_source_id": "owner", "heading_vector": [1.0], "content_vector": [1.0]}

    class Store:
        async def read_vector_batches(self, name, fields, *, ids, data_source_id, batch_size):
            assert (name, list(ids), data_source_id) == ("source_chunks", ["b"], "owner")
            yield SimpleNamespace(to_pylist=lambda: [row])

    await reader.verify(Store(), dimensions=1)
    row["heading_vector"] = [float("nan")]
    with pytest.raises(StorageError, match="Invalid chunks"):
        await reader.verify(Store(), dimensions=1)
    row["data_source_id"] = "other"
    with pytest.raises(StorageError, match="Missing or misrouted chunks"):
        await reader.verify(Store(), dimensions=1)
