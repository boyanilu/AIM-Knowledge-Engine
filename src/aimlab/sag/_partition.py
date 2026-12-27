"""Relational access for exclusively owned, unpublished import partitions."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from aimlab.sag.exceptions import InvalidInputError, SagError, StateError, StorageError

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


def _validate_id(source: str) -> None:
    # DataSource and its foreign keys use CHAR(36). Reject values a driver might
    # truncate or pad to a different, existing key.
    if (
        not isinstance(source, str)
        or not 1 <= len(source) <= 36
        or source.strip() != source
        or "\x00" in source
    ):
        raise InvalidInputError("Expected an exact nonblank data source ID of up to 36 characters")


def _missing_sqlite_file(session: AsyncSession) -> bool:
    url = session.get_bind().engine.url
    path = url.database
    if url.get_backend_name() != "sqlite" or not path or path == ":memory:":
        return False
    return not path.startswith("file:") and not Path(path).is_file()


async def _owner_exists(session: AsyncSession, source: str, *, lock: bool) -> bool:
    from sqlalchemy import select

    from aimlab.sag.db import DataSource

    query = select(DataSource.id).where(DataSource.id == source)
    found = await session.scalar(query.with_for_update() if lock else query)
    if found is not None and found != source:
        raise StateError("Ambiguous data source identifier")
    return found is not None


async def partition_exists(sessions: async_sessionmaker[AsyncSession], data_source_id: str) -> bool:
    """Check for an exact relational owner without provisioning a file, schema or range."""
    from sqlalchemy import inspect

    from aimlab.sag.db import DataSource

    _validate_id(data_source_id)
    try:
        async with sessions() as session:
            if _missing_sqlite_file(session):
                return False
            connection = await session.connection()
            if not await connection.run_sync(
                lambda conn: inspect(conn).has_table(DataSource.__tablename__)
            ):
                return False
            return await _owner_exists(session, data_source_id, lock=False)
    except SagError:
        raise
    except Exception as exc:
        raise StorageError("Could not inspect the partition owner") from exc


async def delete_unpublished_partition_rows(
    sessions: async_sessionmaker[AsyncSession], data_source_id: str
) -> None:
    """Remove the SQL rows of an unpublished import in one transaction.

    The caller must exclude writers and confirm the vector sweep first. Use
    DataEngine.delete_data_source for a managed range with operations and fences.
    """
    from sqlalchemy import and_, cast, delete, literal
    from sqlalchemy.dialects.mysql import BINARY

    from aimlab.sag.db import DataSource, Entity, KBDocument, SourceEvent

    _validate_id(data_source_id)
    try:
        async with sessions.begin() as session:
            if _missing_sqlite_file(session):
                return
            await _owner_exists(session, data_source_id, lock=True)
            mysql = session.get_bind().dialect.name in {"mysql", "mariadb"}
            # Events and entities can restrict cascades. KBDocument has no FK,
            # so its cleanup is still necessary after a missing owner.
            for model, key in (
                (SourceEvent, SourceEvent.data_source_id),
                (Entity, Entity.data_source_id),
                (KBDocument, KBDocument.data_source_id),
                (DataSource, DataSource.id),
            ):
                match = key == data_source_id
                if mysql:
                    # Preserve the indexed comparison while excluding collation aliases.
                    match = and_(match, cast(key, BINARY) == cast(literal(data_source_id), BINARY))
                await session.execute(delete(model).where(match))
    except SagError:
        raise
    except Exception as exc:
        raise StorageError("Could not delete the unpublished partition") from exc
