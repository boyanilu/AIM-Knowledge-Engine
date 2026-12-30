"""Public partition cleanup must preserve adjacent owners and survive a failed transaction."""

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from aimlab.sag.db import DataSource, KBDocument, SAGFence, SAGOperation
from aimlab.sag.db.schema import create_missing_relation_tables
from aimlab.sag.exceptions import (
    InvalidInputError,
    OperationConflictError,
    StaleFenceError,
    StateError,
    StorageError,
)
from aimlab.sag.storage import (
    delete_unpublished_partition_rows,
    partition_exists,
    pending_partition_delete,
)


async def test_probe_does_not_provision_or_accept_collation_aliases(tmp_path):
    path = tmp_path / "missing.db"
    db = create_async_engine(f"sqlite+aiosqlite:///{path}")
    sessions = async_sessionmaker(db)
    try:
        for value in (None, 1, "", " ", "src ", "src\0", "a" * 37):
            with pytest.raises(InvalidInputError):
                await delete_unpublished_partition_rows(sessions, value)
        assert not await partition_exists(sessions, "src")
        assert (
            await pending_partition_delete(
                sessions, "src", owner_id="collector", request_digest="a" * 64
            )
            is None
        )
        await delete_unpublished_partition_rows(sessions, "src")
        assert not path.exists()
        async with db.begin() as connection:
            await connection.execute(text("SELECT 1"))
        assert not await partition_exists(sessions, "src")
        async with db.begin() as connection:
            await connection.execute(
                text("CREATE TABLE data_source (id TEXT COLLATE NOCASE PRIMARY KEY)")
            )
            await connection.execute(text("INSERT INTO data_source VALUES ('Src')"))
        for call in (partition_exists, delete_unpublished_partition_rows):
            with pytest.raises(StateError, match="Ambiguous"):
                await call(sessions, "src")
        assert await partition_exists(sessions, "Src")
    finally:
        await db.dispose()


async def test_unpublished_delete_rolls_back_and_replays_without_an_owner(tmp_path):
    db = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'imports.db'}")
    sessions = async_sessionmaker(db)
    try:
        await create_missing_relation_tables(db, "normal")
        async with sessions.begin() as session:
            for owner in ("retired", "live"):
                session.add(DataSource(id=owner, name=owner))
                session.add(KBDocument(id=owner, name=owner, data_source_id=owner))
            await session.execute(
                text(
                    "CREATE TRIGGER block_delete BEFORE DELETE ON data_source "
                    "BEGIN SELECT RAISE(ABORT, 'blocked'); END"
                )
            )
        with pytest.raises(StorageError):
            await delete_unpublished_partition_rows(sessions, "retired")
        assert await partition_exists(sessions, "retired")
        async with sessions.begin() as session:
            assert await session.get(KBDocument, "retired") is not None
            await session.execute(text("DROP TRIGGER block_delete"))
        await delete_unpublished_partition_rows(sessions, "retired")
        assert not await partition_exists(sessions, "retired")
        async with sessions.begin() as session:
            session.add(KBDocument(id="orphan", name="orphan", data_source_id="retired"))
        await delete_unpublished_partition_rows(sessions, "retired")
        assert await partition_exists(sessions, "live")
        async with sessions() as session:
            assert list(await session.scalars(select(KBDocument.id))) == ["live"]
    finally:
        await db.dispose()


@pytest.mark.parametrize("foreign_keys", [0, 1])
async def test_reusing_unpublished_partition_never_reveals_old_import(foreign_keys):
    from aimlab.sag.db import Article, ArticleSection, EntityType, EventEntity
    from aimlab.sag.partitions import PartitionWriter, inspect_imported_partition

    db = create_async_engine("sqlite+aiosqlite://")
    sessions = async_sessionmaker(db)
    try:
        async with db.begin() as connection:
            await connection.exec_driver_sql(f"PRAGMA foreign_keys={foreign_keys}")
        await create_missing_relation_tables(db, "normal")
        async with sessions.begin() as session:
            for key in ("target", "Target"):
                writer = PartitionWriter(session, key)
                await writer.reserve(key)
                await writer.add("articles", id=key, title=key)
                await writer.add(
                    "sections", id=key, article_id=key, rank=1, heading=key, content=key
                )
                binding = {"id": key, "source_type": "ARTICLE", "source_id": key, "article_id": key}
                await writer.add("chunks", **binding)
                await writer.add("events", **binding, title=key, summary="", content=key)
                await writer.add("types", id=key, type="item", name=key)
                await writer.add(
                    "entities",
                    id=key,
                    entity_type_id=key,
                    type="item",
                    name=key,
                    normalized_name=key,
                )
                await writer.add("event_entities", id=key, event_id=key, entity_id=key)
                await writer.finish()
        await delete_unpublished_partition_rows(sessions, "target")
        async with sessions.begin() as session:
            assert await session.scalar(text("PRAGMA foreign_keys")) == foreign_keys
            writer = PartitionWriter(session, "target")
            await writer.reserve("new")
            await writer.finish()
            counts, sample = await inspect_imported_partition(session, "target")
            assert not any(counts.values()) and sample is None
            assert (await inspect_imported_partition(session, "Target"))[1] == "Target"
            for model in (Article, ArticleSection, EntityType, EventEntity):
                assert list(await session.scalars(select(model.id))) == ["Target"]
    finally:
        await db.dispose()


async def test_delete_recovery_returns_only_the_unfinished_owner_and_current_epoch(tmp_path):
    from aimlab.sag._operation_store import OperationStore, _isolation_scope
    from aimlab.sag.operations import DeleteDataSourceRequest, OperationContext

    db = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'replay.db'}")
    sessions = async_sessionmaker(db, expire_on_commit=False)
    request = DeleteDataSourceRequest(
        data_source_id="retired",
        context=OperationContext(
            operation_id="old",
            idempotency_key="key",
            request_digest="a" * 64,
            owner_id="collector",
            fence_scope="retired",
            fence_token=1,
            isolation="input",
        ),
    )

    async def recover(source="retired", owner="collector", digest="a" * 64):
        return await pending_partition_delete(
            sessions, source, owner_id=owner, request_digest=digest
        )

    try:
        await create_missing_relation_tables(db, "normal")
        async with sessions.begin() as session:
            session.add(DataSource(id="retired", name="retired"))
        store = OperationStore(sessions, "retired")
        await store.begin_delete_data_source(request)
        assert await recover("Retired") is None
        assert await recover() == request
        claim = await store.claim(request)
        assert claim is not None
        assert await recover() == request
        assert await store.claim(request) is None
        await store.fail(
            "old",
            code="offline",
            message="retry later",
            retryable=True,
            owner_id=request.context.owner_id,
            execution_attempt=claim.state.attempts,
        )
        assert await recover() == request
        with pytest.raises(OperationConflictError):
            await recover(owner="other")
        with pytest.raises(OperationConflictError):
            await recover(digest="b" * 64)
        for field, wrong in (
            ("idempotency_key", "foreign"),
            ("operation_type", "delete_source"),
            ("generation_id", "new-generation"),
            ("data_source_id", "foreign"),
            ("payload_digest", "c" * 64),
        ):
            async with sessions.begin() as session:
                row = await session.get(SAGOperation, "old")
                original = getattr(row, field)
                setattr(row, field, wrong)
            with pytest.raises(OperationConflictError):
                await recover()
            async with sessions.begin() as session:
                setattr(await session.get(SAGOperation, "old"), field, original)
        async with sessions.begin() as session:
            epoch = await session.get(SAGFence, _isolation_scope("delete-epoch", "retired"))
            epoch.fence_token += 1
        with pytest.raises(StaleFenceError):
            await recover()
        with pytest.raises(StaleFenceError):
            await store.begin_delete_data_source(request)
        retired = await store.get("old")
        assert retired.failure_code == "stale_fence" and retired.retryable is False
        assert await recover() is None
    finally:
        await db.dispose()
