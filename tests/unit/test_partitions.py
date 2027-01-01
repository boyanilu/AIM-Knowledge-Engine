"""Real SQLite boundaries for the public article partition operations."""

from datetime import datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from aimlab.sag import partitions
from aimlab.sag.db.models import (
    Article,
    DataSource,
    Entity,
    EventEntity,
    SAGDataSourceManifest,
    SAGSourceManifest,
    SourceChunk,
    SourceEvent,
)
from aimlab.sag.db.schema import create_missing_relation_tables
from aimlab.sag.exceptions import ValidationError
from aimlab.sag.partitions import (
    PARTITION_KINDS,
    PartitionConflict,
    PartitionWriter,
    PublishedPartition,
    inspect_imported_partition,
    restore_partition,
)
from aimlab.sag.vector_rebuild import VectorRebuildReader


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


async def test_private_writer_requires_source_ids(sessions):
    async with sessions() as session:
        writer = PartitionWriter(session, "shadow")
        await writer.reserve("name")
        for kind in ("chunks", "events"):
            with pytest.raises(ValidationError, match="input binding"):
                await writer.add(kind, id="key", source_type="ARTICLE")


async def _write_event(sessions, **changes):
    async with sessions.begin() as session:
        writer = PartitionWriter(session, "shadow")
        await writer.reserve("name", replay=True)
        await writer.add("articles", id="a", title="doc")
        await writer.add(
            "events",
            id="e",
            source_type="ARTICLE",
            source_id="a",
            title="event",
            summary="",
            content="body",
            **changes,
        )
        await writer.finish()


async def test_private_writer_rejects_empty_chunk_id(sessions):
    with pytest.raises(ValidationError, match="chunk reference"):
        await _write_event(sessions, chunk_id="")


def _event(key, **fields):
    return dict(
        id=key,
        source_type="ARTICLE",
        source_id="doc",
        article_id="doc",
        title=key,
        summary="",
        content="body",
        **fields,
    )


@pytest.mark.parametrize("flush", [False, True])
async def test_writer_resolves_a_preceding_parent_across_flush_boundaries(sessions, flush):
    async with sessions.begin() as session:
        writer = PartitionWriter(session, "tree")
        await writer.reserve("tree")
        await writer.add("articles", id="doc", title="doc")
        await writer.add("events", **_event("parent", parent_id=None))
        if flush:
            await writer.flush()
        await writer.add("events", **_event("child", parent_id="parent"))
        await writer.finish()
    async with sessions() as session:
        assert (await session.get(SourceEvent, "child")).parent_id == "parent"
    with pytest.raises(ValidationError, match="dangling"):
        await _write_event(sessions, parent_id="absent")


@pytest.mark.parametrize("placeholder", [{}, {"parent_id": None}])
async def test_replay_compares_the_final_deferred_event_edges(sessions, placeholder):
    async def write(parents):
        async with sessions.begin() as session:
            writer = PartitionWriter(session, "tree")
            await writer.reserve("tree", replay=True)
            await writer.add("articles", id="doc", title="doc")
            for key in ("child", "parent", "other"):
                await writer.add("events", **_event(key, **placeholder))
            if parents is None:
                await writer.flush()
            else:
                await writer.finish(parents)

    await write(None)  # Committed checkpoint before linking forward references.
    await write([("child", "parent")])
    await write([("child", "parent")])
    for replacement in ([], [("child", "other")]):
        with pytest.raises(PartitionConflict, match="parent"):
            await write(replacement)
    async with sessions() as session:
        assert (await session.get(SourceEvent, "child")).parent_id == "parent"


async def test_import_rejects_deleted_events_and_conflicts_on_later_deletion(sessions):
    with pytest.raises(ValidationError, match="deleted event"):
        await _write_event(sessions, status="DELETED")
    await _write_event(sessions)
    async with sessions.begin() as session:
        event = await session.get(SourceEvent, "e")
        event.status = "DELETED"
    with pytest.raises(PartitionConflict, match="events prefix"):
        await _write_event(sessions)


async def test_import_replay_rejects_duplicate_keys_across_batches(sessions):
    async def write(*keys):
        async with sessions.begin() as session:
            writer = PartitionWriter(session, "shadow")
            await writer.reserve("name", replay=True)
            for key in keys:
                await writer.add("articles", id=key, title=key)
                await writer.flush()
            await writer.finish()

    await write("a", "b")
    with pytest.raises(PartitionConflict, match="articles prefix"):
        await write("a", "a", "c")
    await write("a", "b", "c")


async def test_import_replay_preserves_native_datetime_precision(sessions):
    supplied = datetime.fromisoformat("2026-12-31T23:59:59.999999+07:00")

    async def write(value):
        async with sessions.begin() as session:
            writer = PartitionWriter(session, "shadow")
            await writer.reserve("name", replay=True)
            await writer.add("articles", id="a", title="doc", sync_date=value)
            await writer.finish()

    await write(supplied)
    await write(supplied)
    await write(supplied.replace(tzinfo=None))
    with pytest.raises(PartitionConflict, match="articles prefix"):
        await write(supplied - timedelta(microseconds=1))


async def test_import_replay_matches_only_representable_mysql_datetimes(sessions, monkeypatch):
    async def mysql_units(session):
        return {"events": {"start_time": 1_000_000, "end_time": 1_000}}

    monkeypatch.setattr(partitions, "_datetime_units", mysql_units)
    start = datetime.fromisoformat("2026-12-31T23:59:59.500000+07:00")
    end = datetime(2027, 1, 1, 0, 1, 2, 123499)

    async def write(*, resume_tail=False, **changes):
        async with sessions.begin() as session:
            writer = PartitionWriter(session, "shadow")
            await writer.reserve("name", replay=True)
            await writer.add("articles", id="a", title="doc")
            fields = {
                "id": "e",
                "source_id": "a",
                "article_id": "a",
                "source_type": "ARTICLE",
                "title": "event",
                "content": "body",
                "summary": "",
                "start_time": start,
                "end_time": end,
            }
            await writer.add("events", **(fields | changes))
            if resume_tail:
                await writer.add("events", **(fields | {"id": "tail"}))
            await writer.finish()

    await write()
    await write()
    async with sessions.begin() as session:
        event = await session.get(SourceEvent, "e")
        assert event.start_time == datetime(2026, 12, 31, 23, 59, 59)
        assert event.end_time == end.replace(microsecond=123000)
        # A pre-upgrade default MySQL session rounded .500000 into the next year.
        event.start_time = datetime(2027, 1, 1)
    await write()
    for change in (
        {"start_time": start.replace(microsecond=499999)},
        {"start_time": None},
        {"end_time": end.replace(microsecond=124000)},
        {"title": "changed"},
    ):
        with pytest.raises(PartitionConflict, match="events prefix"):
            await write(**change)
    await write(resume_tail=True)
    await write(resume_tail=True)
    async with sessions() as session:
        assert (await session.get(SourceEvent, "e")).start_time == datetime(2027, 1, 1)
        assert (await session.get(SourceEvent, "tail")).start_time == datetime(
            2026, 12, 31, 23, 59, 59
        )


@pytest.mark.parametrize("opengauss", [False, True])
async def test_inspect_links_checks_both_owners_and_visible_events(
    sessions, monkeypatch, opengauss
):
    async with sessions.begin() as session:
        writer = PartitionWriter(session, "scope")
        await writer.reserve("sample")
        await writer.add("articles", id="doc", title="doc")
        await writer.add("types", id="type", type="part", name="part")
        for key in ("kept", "moved", "hidden", "unlinked"):
            await writer.add(
                "entities",
                id=key,
                type="part",
                entity_type_id="type",
                name=key,
                normalized_name=key,
            )
            if key != "unlinked":
                await writer.add("events", **_event(key))
                await writer.add("event_entities", id=key, event_id=key, entity_id=key)
        await writer.finish()
        session.add(DataSource(id="Scope", name="other"))
        (await session.get(Entity, "moved")).data_source_id = "Scope"
        (await session.get(SourceEvent, "hidden")).status = "DELETED"
        # A second edge for a visible event must not borrow the other owner's entity.
        session.add(EventEntity(id="cross", event_id="kept", entity_id="moved"))

    async with sessions() as session:
        if opengauss:
            monkeypatch.setattr(session.get_bind().dialect, "driver", "async_gaussdb")
        assert await inspect_imported_partition(session, "scope") == (
            {"chunks": 0, "events": 2, "entities": 3, "event_entities": 1},
            None,
        )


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
        article = await session.get(Article, "a")
        for generation in ("staged", "PUBLISHED", "published "):
            article.extra_data = {"sag_pipeline": {"generation_id": generation}}
            await session.flush()
            with pytest.raises(ValueError, match="published articles"):
                await PublishedPartition(session, "scope", ["a"]).validate({"a": (1, 0)})
        article.extra_data = {"sag_pipeline": {"generation_id": "published"}}
        await session.flush()
        await PublishedPartition(session, "scope", ["a"]).validate({"a": (1, 0)})


async def test_sqlite_event_walk_keeps_distinct_relations_across_versions(sessions, monkeypatch):
    async with sessions() as session:
        dialect = session.get_bind().dialect
        view = PublishedPartition(session, "scope", ["a"], linked_events_only=True)
        for version in (None, (3, 34, 1), (3, 35, 0)):
            monkeypatch.setattr(dialect, "server_version_info", version)
            query = view._projection("events", peers=True)
            sql = str(query.compile(dialect=dialect))
            assert sql.count("AS MATERIALIZED") == (1 if version == (3, 35, 0) else 0)
            assert "visible_event_keys LEFT OUTER JOIN" in sql
            assert "visible_parent_keys.id = visible_event_keys.parent_id" in sql
            assert "event_depths JOIN visible_event_keys" in sql


async def test_event_projection_only_exposes_parents_in_the_same_publication(sessions):
    async with sessions.begin() as session:
        session.add(DataSource(id="scope", name="sample"))
        session.add(Article(id="a", data_source_id="scope", title="doc"))
        fields = {
            "source_id": "a",
            "article_id": "a",
            "source_type": "ARTICLE",
            "data_source_id": "scope",
            "title": "event",
            "content": "body",
            "summary": "",
        }
        parents = {
            "visible": {},
            "hidden": {"generation_id": "retired"},
            "removed": {"status": "DELETED"},
        }
        for key, changes in parents.items():
            session.add(SourceEvent(id=key, extra_data={"label": key}, **fields, **changes))
        await session.flush()
        for key in parents:
            session.add(SourceEvent(id=f"child-{key}", parent_id=key, level=1, **fields))

    async with sessions() as session:
        view = PublishedPartition(session, "scope", ["a"])
        rows = {row["id"]: row async for row in view.rows("events", peers=True)}
        assert rows["child-visible"]["parent_id"] == "visible"
        assert rows["child-visible"]["parent_extra_data"] == {"label": "visible"}
        for key in ("hidden", "removed"):
            assert key not in rows
            child = rows[f"child-{key}"]
            assert child["parent_id"] is None and child["parent_extra_data"] is None
            assert child["level"] == 0
        events = [row async for kind, batch in view.snapshot() if kind == "events" for row in batch]
        assert {row["parent_id"] for row in events} == {None, "visible"}


async def test_filtered_tree_rebases_descendants_before_restore_and_rebuild(sessions):
    async with sessions.begin() as session:
        writer = PartitionWriter(session, "tree")
        await writer.reserve("tree")
        await writer.add("articles", id="doc", title="doc")
        await writer.add("articles", id="other", title="other")
        for depth, key in enumerate(("root", "parent", "child")):
            await writer.add("events", **_event(key, level=depth))
        other = _event("outside")
        other.update(source_id="other", article_id="other")
        await writer.add("events", **other)
        await writer.add("types", id="type", type="part", name="part")
        for key in ("valve", "unlinked", "outside"):
            await writer.add(
                "entities",
                id=key,
                type="part",
                entity_type_id="type",
                name=key,
                normalized_name=key,
            )
        for key in ("child", "parent"):
            await writer.add("event_entities", id="link-" + key, event_id=key, entity_id="valve")
        await writer.add("event_entities", id="other-link", event_id="outside", entity_id="outside")
        await writer.finish([("parent", "root"), ("child", "parent")])

    async with sessions() as session:
        full = PublishedPartition(session, "tree", ["doc"])
        assert {r["id"]: r["level"] async for r in full.rows("events")} == {
            "root": 0,
            "parent": 1,
            "child": 2,
        }
        view = PublishedPartition(session, "tree", ["doc"], linked_events_only=True)
        # Keep both edges but export their shared entity only once.
        for selected in (full, view):
            assert await selected.count("entities") == 1
            assert [r["id"] async for r in selected.rows("entities")] == ["valve"]
            assert [key async for batch in selected.id_batches("entities") for key in batch] == [
                "valve"
            ]
            assert [r["id"] async for r in selected.rows("event_entities", peers=True)] == [
                "link-child",
                "link-parent",
            ]
        # IDs sort child before parent, regardless of the insertion order.
        assert [
            (r["id"], r["parent_id"], r["level"]) async for r in view.rows("events", peers=True)
        ] == [
            ("child", "parent", 1),
            ("parent", None, 0),
        ]
        records = [item async for item in view.snapshot()]

    async def batches():
        for item in records:
            yield item

    async def keys():
        for kind, batch in records:
            for record in batch:
                yield kind, record["id"]

    counts = dict.fromkeys(PARTITION_KINDS, 0)
    for kind, batch in records:
        counts[kind] += len(batch)
    async with sessions.begin() as session:
        ids = await restore_partition(session, "copy", "copy", counts, keys(), batches())
    reader = VectorRebuildReader(sessions, "copy", document_ids=None)
    assert {
        r.event_title: (r.payload["level"], r.payload["parent_id"])
        async for batch in reader.batches("event_entities")
        for r in batch
    } == {"child": (1, ids["events"]["parent"]), "parent": (0, None)}


async def test_export_rejects_a_cycle_without_silently_dropping_events(sessions):
    async with sessions.begin() as session:
        writer = PartitionWriter(session, "cycle")
        await writer.reserve("cycle")
        await writer.add("articles", id="doc", title="doc")
        for key in ("left", "right"):
            await writer.add("events", **_event(key))
        await writer.finish([("left", "right"), ("right", "left")])
    async with sessions() as session:
        view = PublishedPartition(session, "cycle", ["doc"])
        with pytest.raises(ValidationError, match="cyclic"):
            _ = [row async for row in view.rows("events")]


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
