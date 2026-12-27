"""Public partition cleanup must preserve adjacent owners and survive a failed transaction."""

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from aimlab.sag.db import DataSource, KBDocument
from aimlab.sag.db.schema import create_missing_relation_tables
from aimlab.sag.exceptions import InvalidInputError, StateError, StorageError
from aimlab.sag.storage import delete_unpublished_partition_rows, partition_exists


async def test_probe_does_not_provision_or_accept_collation_aliases(tmp_path):
    path = tmp_path / "missing.db"
    db = create_async_engine(f"sqlite+aiosqlite:///{path}")
    sessions = async_sessionmaker(db)
    try:
        for value in (None, 1, "", " ", "src ", "src\0", "a" * 37):
            with pytest.raises(InvalidInputError):
                await delete_unpublished_partition_rows(sessions, value)
        assert not await partition_exists(sessions, "src")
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
