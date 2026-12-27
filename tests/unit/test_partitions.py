"""Real SQLite boundaries for the public article partition operations."""

from datetime import datetime

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from aimlab.sag.db.models import (
    Article,
    DataSource,
    SAGDataSourceManifest,
    SAGSourceManifest,
    SourceChunk,
    SourceEvent,
)
from aimlab.sag.db.schema import create_missing_relation_tables
from aimlab.sag.partitions import (
    PARTITION_KINDS,
    PartitionConflict,
    PartitionWriter,
    PublishedPartition,
    inspect_imported_partition,
    restore_partition,
)


@pytest.fixture
async def sessions(tmp_path):
    db = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'partition.db'}")
    try:
        await create_missing_relation_tables(db, "normal")
        yield async_sessionmaker(db, expire_on_commit=False)
    finally:
        await db.dispose()


async def test_private_writer_checks_cross_partition_edges_and_inactive_sources(sessions):
    async with sessions.begin() as session:
        target = PartitionWriter(session, "original")
        await target.reserve("original")
        await target.add("articles", id="a", title="original")
        await target.finish()
        session.add(SAGDataSourceManifest(data_source_id="original", active=False))

    with pytest.raises(ValueError, match="reference"):
        async with sessions.begin() as session:
            target = PartitionWriter(session, "shadow")
            await target.reserve("shadow")
            await target.add("chunks", id="c", source_type="ARTICLE", source_id="a", article_id="a")
            await target.finish()
    async with sessions() as session:
        assert await session.get(DataSource, "shadow") is None
        with pytest.raises(ValueError, match="active"):
            await PublishedPartition(session, "original", ["a"]).validate()
        with pytest.raises(PartitionConflict, match="inactive"):
            await PartitionWriter(session, "original").reserve("shadow", replay=True)
        assert await inspect_imported_partition(session, "original") is None


async def test_import_inspection_uses_exact_owner_and_visible_generation(sessions):
    async with sessions.begin() as session:
        session.add(DataSource(id="scope", name="sample"))
        session.add(Article(id="a", data_source_id="scope", title="doc"))
        session.add(
            SAGSourceManifest(
                data_source_id="scope",
                source_id="a",
                source_type="ARTICLE",
                operation_id="op",
                fence_scope="scope",
                fence_token=1,
                status="ready",
                active_generation_id="published",
            )
        )
        for key, generation in (("a", "PUBLISHED"), ("b", "published "), ("c", "published")):
            session.add(
                SourceChunk(
                    id=key,
                    data_source_id="scope",
                    source_id="a",
                    source_type="ARTICLE",
                    article_id="a",
                    generation_id=generation,
                )
            )
    async with sessions() as session:
        for missing in ("SCOPE", "scope ", "missing"):
            assert await inspect_imported_partition(session, missing) is None
        assert await inspect_imported_partition(session, "scope") == (
            {"chunks": 1, "events": 0, "entities": 0, "event_entities": 0},
            "c",
        )
        view = PublishedPartition(session, "scope", ["a"])
        assert [row["id"] async for row in view.rows("chunks")] == ["c"]
        assert [row["id"] async for row in view.rows("articles")] == ["a"]


async def test_restore_old_records_remaps_forward_parents_and_checks_inventory(sessions):
    doc = {"id": "doc", "title": "old", "created_time": "2025-01-01T12:00:00"}
    event = {
        "article_id": "doc",
        "source_id": "doc",
        "source_type": "ARTICLE",
        "summary": "old",
        "content": "old",
    }
    records = (
        ("articles", doc),
        ("events", dict(event, id="a", title="child", parent_id="z")),
        ("events", dict(event, id="z", title="parent", parent_id=None)),
    )
    counts = dict.fromkeys(PARTITION_KINDS, 0)
    counts.update(articles=1, events=2)

    async def keys():
        for kind, record in records:
            yield kind, record["id"]

    async def batches():
        for kind, record in records:
            yield kind, [record]

    async with sessions.begin() as session:
        ids = await restore_partition(session, "target", "restored", counts, keys(), batches())
        article = await session.get(Article, ids["articles"]["doc"])
        assert article.created_time == datetime(2025, 1, 1, 12)
        child = await session.get(SourceEvent, ids["events"]["a"])
        assert child.parent_id == ids["events"]["z"] != "z"
        assert child.article_id == article.id != "doc"

    with pytest.raises(IntegrityError):
        async with sessions.begin() as session:
            await restore_partition(session, "target", "foreign", counts, keys(), batches())
    with pytest.raises(ValueError, match="reference"):
        async with sessions.begin() as session:
            records[1][1]["parent_id"] = "missing"
            await restore_partition(session, "broken", "broken", counts, keys(), batches())
    async with sessions() as session:
        assert (await session.scalars(select(DataSource.id))).all() == ["target"]
        assert (await session.get(DataSource, "target")).name == "restored"
