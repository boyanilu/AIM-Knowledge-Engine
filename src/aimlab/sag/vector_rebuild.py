"""Bounded reads and schema checks for rebuilding normal-mode vector generations.

The host selects documents, owns the candidate generation and persists progress.
Each page is detached before embedding or vector I/O starts.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any, NamedTuple

from sqlalchemy import String, and_, bindparam, func, select
from sqlalchemy.orm import contains_eager, joinedload, selectinload

from aimlab.sag.config import EngineConfig
from aimlab.sag.core.adapters import AdapterRegistry, EmbeddingAdapter, VectorStore, registry
from aimlab.sag.core.resources import build_storage, close_model
from aimlab.sag.core.storage.index_schemas import valid_cosine_vector
from aimlab.sag.core.storage.schema import prepare_vector_schema
from aimlab.sag.db.models import Entity, EventEntity, SourceChunk, SourceEvent
from aimlab.sag.exceptions import (
    InvalidInputError,
    StorageError,
    StorageInitializationRequiredError,
    StorageModeError,
    StorageSchemaMismatchError,
)
from aimlab.sag.readers._scope import any_id, same_id, visible_generation


class _Collection(NamedTuple):
    model: Any
    checkpoint: str
    name: str
    fields: tuple[str, ...]


# Cursor names are persisted in existing jobs, independent of future table names.
_COLLECTIONS = {
    "chunks": _Collection(
        SourceChunk, "source_chunk", "source_chunks", ("heading_vector", "content_vector")
    ),
    "events": _Collection(
        SourceEvent, "source_event", "event_vectors_wide", ("title_vector", "content_vector")
    ),
    "entities": _Collection(Entity, "entity", "entity_vectors", ("vector",)),
    "event_entities": _Collection(EventEntity, "event_entity", "event_entity_vectors", ("vector",)),
}


def vector_count(counts: Mapping[str, int]) -> int:
    """Count physical vectors, including each role in a multi-vector record."""
    return sum(len(spec.fields) * counts.get(kind, 0) for kind, spec in _COLLECTIONS.items())


@dataclass(frozen=True, slots=True)
class VectorRebuildRecord:
    """A detached record with its vector payload and optional relation context."""

    id: str
    payload: dict[str, Any]
    extra_data: dict[str, Any]
    event_title: str = ""
    entity_name: str = ""


def _project(row: Any) -> VectorRebuildRecord:
    extra = row.extra_data or {}
    if isinstance(row, SourceChunk):
        payload = {
            "id": row.id,
            "chunk_id": row.id,
            "source_id": row.source_id,
            "data_source_id": row.data_source_id,
            "generation_id": row.generation_id,
            "rank": row.rank,
            "heading": row.heading,
            "content": row.content,
            "references": row.references or [],
            "chunk_type": extra.get("chunk_type", "TEXT"),
            "content_length": row.chunk_length,
        }
    elif isinstance(row, SourceEvent):
        from aimlab.sag.modules.extract.saver import EventSaver

        if any(
            link.entity is None or link.entity.data_source_id != row.data_source_id
            for link in row.event_associations
        ):
            raise InvalidInputError("Event has an invalid entity binding")
        payload = EventSaver.event_vector_payload(row)
    elif isinstance(row, Entity):
        payload = {
            "id": row.id,
            "entity_id": row.id,
            "data_source_id": row.data_source_id,
            "source_config_id": row.data_source_id,
            "type": row.type,
            "name": row.name,
            "normalized_name": row.normalized_name,
            "description": row.description or "",
            "created_time": row.created_time.isoformat() if row.created_time else None,
        }
    else:
        event = row.event
        if row.entity is None or row.entity.data_source_id != event.data_source_id:
            raise InvalidInputError("Relation has an invalid entity binding")
        payload = {
            "id": row.id,
            "event_id": row.event_id,
            "entity_id": row.entity_id,
            "data_source_id": event.data_source_id,
            "source_config_id": event.data_source_id,
            "source_id": event.source_id,
            "generation_id": event.generation_id,
            "source_type": event.source_type,
            "article_id": event.article_id,
            "conversation_id": event.conversation_id,
            "parent_id": event.parent_id,
            "level": event.level,
            "description": row.description or "",
            "created_time": row.created_time.isoformat() if row.created_time else None,
        }
        return VectorRebuildRecord(row.id, payload, extra, event.title, row.entity.name)
    return VectorRebuildRecord(row.id, payload, extra)


async def _candidate_dimensions(store: VectorStore, configured: int | None) -> int:
    if configured is not None:
        return configured
    # Normal-mode collections share one width. Read it from the physical schema
    # so a malformed first row cannot define the contract for subsequent rows.
    name = _COLLECTIONS["chunks"].name
    width = await store.validate_schema_object(name, None)
    if width is None:
        raise StorageInitializationRequiredError(
            "Incomplete candidate vector schema", missing_objects=[name]
        )
    if type(width) is not int or width < 1:
        raise StorageSchemaMismatchError("Invalid candidate vector width")
    return width


class VectorRebuildReader:
    """Read a published selection or an isolated import using caller-owned sessions.

    A document list selects active generations, including unmanaged legacy rows.
    An empty list selects nothing. Use None only for a private import partition
    that has not been published yet, including its unlinked entities.
    """

    def __init__(
        self, session_factory: Any, data_source_id: str, *, document_ids: Sequence[str] | None
    ) -> None:
        if not isinstance(data_source_id, str) or not data_source_id.strip():
            raise InvalidInputError("A vector rebuild requires a data source")
        self._source = data_source_id
        self._sessions = session_factory
        chunks = select(SourceChunk).where(same_id(SourceChunk.data_source_id, data_source_id))
        event_scope = same_id(SourceEvent.data_source_id, data_source_id)
        entities = select(Entity).where(same_id(Entity.data_source_id, data_source_id))
        if document_ids is not None:
            if isinstance(document_ids, str) or any(
                not isinstance(item, str) or not item.strip() for item in document_ids
            ):
                raise InvalidInputError("Document IDs must be a collection of non-empty strings")
            # Typed, quoted literals avoid SQLite's bind limit for large selections.
            ids = bindparam(
                "published_ids",
                value=list(document_ids),
                expanding=True,
                literal_execute=True,
                type_=String(),
            )
            chunks = chunks.where(
                any_id(SourceChunk.source_id, ids), visible_generation(SourceChunk)
            )
            event_scope = and_(
                event_scope,
                any_id(SourceEvent.source_id, ids),
                visible_generation(SourceEvent),
                SourceEvent.not_deleted(),
            )
        links = select(EventEntity).join(EventEntity.event).where(event_scope)
        if document_ids is not None:
            entities = entities.where(Entity.id.in_(links.with_only_columns(EventEntity.entity_id)))
        self._queries: dict[str, Any] = {
            "chunks": chunks,
            "events": select(SourceEvent).where(event_scope),
            "entities": entities,
            "event_entities": links,
        }

    @staticmethod
    def checkpoint_key(kind: str) -> str:
        return _COLLECTIONS[kind].checkpoint

    @staticmethod
    def collection(kind: str) -> str:
        return _COLLECTIONS[kind].name

    async def counts(self) -> dict[str, int]:
        async with self._sessions() as session:
            return {
                kind: int(
                    await session.scalar(select(func.count()).select_from(query.subquery())) or 0
                )
                for kind, query in self._queries.items()
            }

    async def _pages(
        self,
        kind: str,
        *,
        after: str,
        batch_size: int,
        ids_only: bool,
    ) -> AsyncIterator[Sequence[Any]]:
        if batch_size < 1:
            raise InvalidInputError("A rebuild page size must be positive")
        model = _COLLECTIONS[kind].model
        query = self._queries[kind].order_by(model.id).limit(batch_size)
        if ids_only:
            query = query.with_only_columns(model.id)
        elif kind == "events":
            query = query.options(
                selectinload(SourceEvent.event_associations).joinedload(EventEntity.entity)
            )
        elif kind == "event_entities":
            query = query.options(contains_eager(EventEntity.event), joinedload(EventEntity.entity))
        while True:
            async with self._sessions() as session:
                statement = query.where(model.id > after) if after else query
                rows = (await session.scalars(statement)).all()
            if not rows:
                return
            after = rows[-1] if ids_only else rows[-1].id
            yield rows
            if len(rows) < batch_size:
                return

    async def batches(
        self, kind: str, *, after: str = "", batch_size: int = 50
    ) -> AsyncIterator[list[VectorRebuildRecord]]:
        """Resume strictly after the last successfully written ID of this kind."""
        async for rows in self._pages(kind, after=after, batch_size=batch_size, ids_only=False):
            yield [_project(row) for row in rows]

    async def verify(self, vector_store: VectorStore, *, dimensions: int | None) -> None:
        """Check all vector roles for a complete rebuild, including headings and titles."""
        dimensions = await _candidate_dimensions(vector_store, dimensions)
        for kind, spec in _COLLECTIONS.items():
            async for ids in self._pages(kind, after="", batch_size=64, ids_only=True):
                pending = set(ids)
                async for batch in vector_store.read_vector_batches(
                    spec.name,
                    spec.fields,
                    ids=ids,
                    data_source_id=self._source,
                    batch_size=64,
                ):
                    for row in batch.to_pylist():
                        if row["id"] not in pending or row["data_source_id"] != self._source:
                            raise StorageError(
                                f"Missing or misrouted {kind} record in the candidate index"
                            )
                        pending.remove(row["id"])
                        for field in spec.fields:
                            if not valid_cosine_vector(row[field], dimensions):
                                raise StorageError(f"Invalid {kind} vector in the candidate index")
                if pending:
                    raise StorageError(f"Missing or misrouted {kind} record in the candidate index")


@dataclass(frozen=True, slots=True)
class VectorRebuildTarget:
    session_factory: Any
    vector_store: VectorStore
    embedding_client: EmbeddingAdapter


def _require_normal_mode(config: EngineConfig) -> None:
    if config.storage_mode != "normal":
        raise StorageModeError("Vector rebuilds require storage_mode='normal'")


@asynccontextmanager
async def open_vector_rebuild(
    config: EngineConfig,
    *,
    adapters: AdapterRegistry | None = None,
) -> AsyncIterator[VectorRebuildTarget]:
    """Prepare a candidate vector schema and own only the resources needed to rebuild it."""
    _require_normal_mode(config)
    async with AsyncExitStack() as stack:
        storage = build_storage(config, adapters=adapters)
        stack.push_async_callback(storage.aclose)
        scan = await prepare_vector_schema(
            storage.vector,
            storage_mode=config.storage_mode,
            dimensions=config.embedding.schema_dimensions,
            create_missing=True,
        )
        if scan.missing_objects:
            raise StorageInitializationRequiredError(
                "Incomplete target vector schema", missing_objects=list(scan.missing_objects)
            )
        embedding = (adapters or registry).create_embedding(config=config.embedding)
        stack.push_async_callback(close_model, embedding)
        yield VectorRebuildTarget(storage.relational.session_factory(), storage.vector, embedding)


async def count_published_vectors(
    config: EngineConfig,
    data_source_id: str,
    document_ids: Sequence[str],
    *,
    adapters: AdapterRegistry | None = None,
) -> int:
    _require_normal_mode(config)
    if not document_ids:
        return 0
    storage = build_storage(config, adapters=adapters)
    try:
        reader = VectorRebuildReader(
            storage.relational.session_factory(),
            data_source_id,
            document_ids=document_ids,
        )
        return vector_count(await reader.counts())
    finally:
        await storage.aclose()


async def verify_published_vectors(
    config: EngineConfig,
    data_source_id: str | None,
    document_ids: Sequence[str],
    *,
    adapters: AdapterRegistry | None = None,
) -> None:
    """Inspect the candidate schema without creating missing indexes, even for an empty workspace."""
    _require_normal_mode(config)
    storage = build_storage(config, adapters=adapters)
    try:
        dimensions = await _candidate_dimensions(storage.vector, config.embedding.schema_dimensions)
        scan = await prepare_vector_schema(
            storage.vector,
            storage_mode=config.storage_mode,
            dimensions=dimensions,
            create_missing=False,
        )
        if scan.missing_objects:
            raise StorageInitializationRequiredError(
                "Incomplete candidate vector schema", missing_objects=list(scan.missing_objects)
            )
        if document_ids:
            reader = VectorRebuildReader(
                storage.relational.session_factory(),
                data_source_id or "",
                document_ids=document_ids,
            )
            await reader.verify(storage.vector, dimensions=dimensions)
    finally:
        await storage.aclose()
