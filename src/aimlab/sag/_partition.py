"""Relational access for exclusively owned, unpublished import partitions."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from aimlab.sag.exceptions import InvalidInputError, SagError, StateError, StorageError

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from aimlab.sag.operations import DeleteDataSourceRequest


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


async def pending_partition_delete(
    sessions: async_sessionmaker[AsyncSession],
    data_source_id: str,
    *,
    owner_id: str,
    request_digest: str,
) -> DeleteDataSourceRequest | None:
    """Recover the caller's unfinished input-isolated range delete, without claiming it.

    Only the current range fence can identify a command. Re-submit the returned
    request through DataEngine.delete_data_source to recheck the execution lease
    and both fences under the normal mutation guard.
    """
    from sqlalchemy import inspect, select

    from aimlab.sag._operation_store import _INPUT_GUARD, _isolation_scope, _payload_digest
    from aimlab.sag.db import SAGFence, SAGOperation
    from aimlab.sag.exceptions import OperationConflictError, StaleFenceError
    from aimlab.sag.operations import DeleteDataSourceRequest

    _validate_id(data_source_id)
    if not owner_id or not request_digest:
        raise InvalidInputError("Expected an owner and request digest for delete recovery")
    try:
        async with sessions() as session:
            if _missing_sqlite_file(session):
                return None
            connection = await session.connection()
            if not await connection.run_sync(
                lambda conn: inspect(conn).has_table(SAGFence.__tablename__)
            ):
                return None
            scope = _isolation_scope("range-delete", data_source_id)
            fence = await session.get(SAGFence, scope)
            if fence is None:
                return None
            row = await session.scalar(
                select(SAGOperation).where(
                    SAGOperation.data_source_id == data_source_id,
                    SAGOperation.operation_id == fence.operation_id,
                )
            )
            if (
                row is None
                or row.operation_id != fence.operation_id
                or row.data_source_id != data_source_id
                or row.operation_type != "delete_data_source"
                or row.source_id is not None
                or row.generation_id is not None
                or row.fence_scope != scope
                or fence.fence_scope != scope
                or row.fence_token != fence.fence_token
            ):
                raise OperationConflictError("Range delete does not match its fence")
            if row.status == "succeeded" or (row.status == "failed" and row.retryable is False):
                return None
            if not (
                row.status in ("accepted", "running")
                or (row.status == "failed" and row.retryable is True)
            ) or row.checkpoint not in (
                "accepted",
                "delete_hidden",
                "vectors_deleted",
                "relations_deleted",
            ):
                raise StateError("Invalid pending range delete status")

            payload = dict(row.request_payload or {})
            guard = payload.pop(_INPUT_GUARD, None)
            parent_scope = _isolation_scope("delete-epoch", data_source_id)
            epoch = await session.get(SAGFence, parent_scope)
            if (
                not isinstance(guard, dict)
                or type(guard.get("delete_epoch")) is not int
                or epoch is None
                or epoch.fence_scope != parent_scope
                or epoch.operation_id != row.operation_id
                or epoch.fence_token != guard.get("delete_epoch")
            ):
                raise StaleFenceError("Pending delete no longer owns the partition epoch")
            request = DeleteDataSourceRequest.model_validate(payload)
            context = request.context
            if (
                request.data_source_id != data_source_id
                or context.owner_id != owner_id
                or row.owner_id not in (None, owner_id)
                or context.operation_id != row.operation_id
                or context.idempotency_key != row.idempotency_key
                or context.request_digest != request_digest
                or row.request_digest != request_digest
                or context.isolation != "input"
                or context.fence_scope != data_source_id
                or context.fence_token != row.fence_token
                or _payload_digest(request) != row.payload_digest
            ):
                raise OperationConflictError(
                    "Pending range delete does not match the caller's command"
                )
            return request
    except SagError:
        raise
    except Exception as exc:
        raise StorageError("Could not recover the pending partition delete") from exc


async def _delete_sqlite_dependents(session: AsyncSession, source: str) -> None:
    """Replace the missing cascades on a host connection with foreign keys disabled."""
    from sqlalchemy import delete, or_, select

    from aimlab.sag.db import (
        Article,
        ArticleSection,
        ChatConversation,
        ChatMessage,
        Entity,
        EntityType,
        EventEntity,
        SourceChunk,
        SourceEvent,
    )

    articles = select(Article.id).where(Article.data_source_id == source)
    conversations = select(ChatConversation.id).where(ChatConversation.data_source_id == source)
    events = select(SourceEvent.id).where(SourceEvent.data_source_id == source)
    entities = select(Entity.id).where(Entity.data_source_id == source)
    for model, match in (
        (EventEntity, or_(EventEntity.event_id.in_(events), EventEntity.entity_id.in_(entities))),
        (ArticleSection, ArticleSection.article_id.in_(articles)),
        (ChatMessage, ChatMessage.conversation_id.in_(conversations)),
        (SourceChunk, SourceChunk.data_source_id == source),
        (EntityType, or_(EntityType.data_source_id == source, EntityType.article_id.in_(articles))),
        (Article, Article.data_source_id == source),
        (ChatConversation, ChatConversation.data_source_id == source),
    ):
        await session.execute(
            delete(model).where(match).execution_options(synchronize_session=False)
        )


async def delete_unpublished_partition_rows(
    sessions: async_sessionmaker[AsyncSession], data_source_id: str
) -> None:
    """Remove the SQL rows of an unpublished import in one transaction.

    The caller must exclude writers and confirm the vector sweep first. Use
    DataEngine.delete_data_source for a managed range with operations and fences.
    """
    from sqlalchemy import and_, cast, delete, literal, text
    from sqlalchemy.dialects.mysql import BINARY

    from aimlab.sag.db import DataSource, Entity, KBDocument, SourceEvent

    _validate_id(data_source_id)
    try:
        async with sessions.begin() as session:
            if _missing_sqlite_file(session):
                return
            await _owner_exists(session, data_source_id, lock=True)
            dialect = session.get_bind().dialect.name
            if dialect == "sqlite" and not await session.scalar(text("PRAGMA foreign_keys")):
                await _delete_sqlite_dependents(session, data_source_id)
            # Events and entities can restrict cascades. KBDocument has no FK,
            # so its cleanup is still necessary after a missing owner.
            for model, key in (
                (SourceEvent, SourceEvent.data_source_id),
                (Entity, Entity.data_source_id),
                (KBDocument, KBDocument.data_source_id),
                (DataSource, DataSource.id),
            ):
                match = key == data_source_id
                if dialect in {"mysql", "mariadb"}:
                    # Preserve the indexed comparison while excluding collation aliases.
                    match = and_(match, cast(key, BINARY) == cast(literal(data_source_id), BINARY))
                await session.execute(delete(model).where(match))
    except SagError:
        raise
    except Exception as exc:
        raise StorageError("Could not delete the unpublished partition") from exc
