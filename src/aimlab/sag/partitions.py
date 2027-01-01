"""Bounded relational snapshots for a selected set of published articles.

Transactions, archive encoding and vector storage belong to the caller. All
queries, column codecs and graph keys are confined to this module.
"""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator, Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from itertools import islice
from typing import Any, cast
from uuid import uuid4

from sqlalchemy import (
    DateTime,
    Numeric,
    String,
    Table,
    and_,
    bindparam,
    func,
    insert,
    literal,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from aimlab.sag.db.models import (
    Article,
    ArticleSection,
    DataSource,
    Entity,
    EntityType,
    EventEntity,
    SAGDataSourceManifest,
    SAGSourceManifest,
    SourceChunk,
    SourceEvent,
)
from aimlab.sag.exceptions import ValidationError
from aimlab.sag.readers._scope import _key, any_id, same_id, visible_generation

_BATCH = 384
_MODELS: dict[str, Any] = {
    "articles": Article,
    "sections": ArticleSection,
    "chunks": SourceChunk,
    "events": SourceEvent,
    "types": EntityType,
    "entities": Entity,
    "event_entities": EventEntity,
}
PARTITION_KINDS = tuple(_MODELS)
_TARGETS = {
    "source_id": "articles",
    "article_id": "articles",
    "entity_type_id": "types",
    "chunk_id": "chunks",
    "event_id": "events",
    "entity_id": "entities",
    "parent_id": "events",
}
Record = dict[str, Any]
KeyMap = dict[str, dict[str, str]]


def _binding(kind: str, row: Record) -> None:
    source_id = row.get("source_id")
    if kind in ("chunks", "events") and (
        row.get("source_type") != "ARTICLE"
        or row.get("conversation_id")
        or not isinstance(source_id, str)
        or not source_id.strip()
        or row.get("article_id") not in (None, source_id)
    ):
        raise ValidationError("Unexpected partition input binding")


async def _active_partition(session: AsyncSession, partition: str) -> bool:
    owner = (
        select(DataSource.id)
        .outerjoin(
            SAGDataSourceManifest,
            same_id(SAGDataSourceManifest.data_source_id, DataSource.id),
        )
        .where(
            same_id(DataSource.id, partition),
            or_(
                SAGDataSourceManifest.data_source_id.is_(None),
                SAGDataSourceManifest.active.is_(True),
            ),
        )
    )
    return bool(partition) and await session.scalar(owner) == partition


def _partition_rows(kind: str, partition: str) -> Any:
    model = _MODELS[kind]
    query = select(*model.__table__.c)
    if kind == "sections":
        return query.join(Article, same_id(model.article_id, Article.id)).where(
            same_id(Article.data_source_id, partition)
        )
    if kind == "event_entities":
        return query.join(SourceEvent, same_id(model.event_id, SourceEvent.id)).where(
            same_id(SourceEvent.data_source_id, partition)
        )
    return query.where(same_id(model.data_source_id, partition))


async def inspect_imported_partition(
    session: AsyncSession,
    partition_id: str,
) -> tuple[dict[str, int], str | None] | None:
    """Count visible imported records and return one chunk key for read-back.

    Private imports can contain unlinked entities. Count them independently
    from associations, while checking both ends of each counted edge.
    """
    if not await _active_partition(session, partition_id):
        return None
    chunks = _partition_rows("chunks", partition_id).where(visible_generation(SourceChunk))
    events = _partition_rows("events", partition_id).where(
        visible_generation(SourceEvent),
        SourceEvent.not_deleted(),
    )
    links = _partition_rows("event_entities", partition_id).where(
        visible_generation(SourceEvent), SourceEvent.not_deleted()
    )
    linked_entity = same_id(Entity.id, EventEntity.entity_id)
    same_partition = same_id(Entity.data_source_id, partition_id)
    if session.get_bind().dialect.driver == "async_gaussdb":
        # Before the first ANALYZE, openGauss can join every entity to every event
        # before checking the edge. A scalar probe keeps the unique entity PK lookup
        # on the inside. EXISTS alone can be flattened back into the same slow join.
        owner = select(literal(1)).where(linked_entity, same_partition).correlate(EventEntity)
        links = links.where(owner.scalar_subquery() == 1)
    else:
        links = links.join(Entity, linked_entity).where(same_partition)
    counts = {}
    for kind, query in (
        ("chunks", chunks),
        ("events", events),
        ("entities", _partition_rows("entities", partition_id)),
        ("event_entities", links),
    ):
        counts[kind] = int(
            await session.scalar(query.with_only_columns(func.count(_MODELS[kind].id))) or 0
        )
    sample = None
    if counts["chunks"]:
        sample = await session.scalar(
            chunks.with_only_columns(SourceChunk.id).order_by(SourceChunk.id).limit(1)
        )
    return counts, sample


class PublishedPartition:
    """Read one publication using the caller's session and maintenance lease.

    A linked-only view omits events with no entity associations. All views
    sever parent links to events outside the selected publication.
    """

    def __init__(
        self,
        session: AsyncSession,
        partition: str,
        articles: Sequence[str],
        *,
        linked_events_only: bool = False,
    ):
        self.session = session
        self.partition = partition
        self.articles = set(articles)
        self.linked_events_only = linked_events_only
        self._validated = False
        ids = bindparam(
            "selected", value=list(articles), expanding=True, literal_execute=True, type_=String()
        )
        manifest = SAGSourceManifest

        def published(model: Any) -> Any:
            if model in (SourceChunk, SourceEvent):
                return select(model).where(
                    same_id(model.data_source_id, partition),
                    any_id(model.source_id, ids),
                    visible_generation(model),
                )
            owner = Article.id if model is Article else ArticleSection.article_id
            query = (
                select(model)
                .outerjoin(
                    manifest,
                    and_(
                        same_id(manifest.data_source_id, partition),
                        same_id(manifest.source_id, owner),
                    ),
                )
                .where(any_id(owner, ids))
            )
            legacy = manifest.source_id.is_(None)
            active = and_(
                same_id(manifest.status, "ready"), manifest.active_generation_id.is_not(None)
            )
            if model is Article:
                # Early managed carriers may omit this field. When present, a
                # staged carrier must not pass even an ID-only verification.
                generation = Article.extra_data["sag_pipeline"]["generation_id"].as_string()
                return query.where(
                    same_id(Article.data_source_id, partition),
                    or_(legacy, active),
                    or_(
                        generation.is_(None),
                        same_id(generation, ""),
                        same_id(generation, manifest.active_generation_id),
                    ),
                )
            return query.join(Article, same_id(Article.id, owner)).where(
                same_id(Article.data_source_id, partition),
                or_(
                    and_(legacy, ArticleSection.generation_id.is_(None)),
                    and_(
                        active, same_id(ArticleSection.generation_id, manifest.active_generation_id)
                    ),
                ),
            )

        chunks = published(SourceChunk)
        events = published(SourceEvent).where(SourceEvent.not_deleted())
        linked = (
            select(EventEntity.id)
            .where(same_id(EventEntity.event_id, SourceEvent.id))
            .correlate(SourceEvent)
            .exists()
        )
        self._unlinked = events.where(~linked)
        # An edge already proves that its event has a link. Check the
        # publication here, and apply the linked-only filter to events below.
        links = select(EventEntity).where(
            events.with_only_columns(SourceEvent.id)
            .where(same_id(SourceEvent.id, EventEntity.event_id))
            .correlate(EventEntity)
            .exists()
        )
        entities = select(Entity).where(same_id(Entity.data_source_id, partition))
        if linked_events_only:
            events = events.where(linked)
            # Resolve visible links once for an export. Looking them up per
            # entity can time out on OceanBase. Include the exact key in
            # DISTINCT so collations cannot fold case or trailing spaces.
            entity_ids = (
                links.with_only_columns(
                    EventEntity.entity_id, _key(EventEntity.entity_id).label("exact_id")
                )
                .distinct()
                .subquery()
            )
            entities = entities.join(
                entity_ids,
                and_(Entity.id == entity_ids.c.entity_id, _key(Entity.id) == entity_ids.c.exact_id),
            )
        else:
            entities = entities.where(
                links.with_only_columns(EventEntity.entity_id)
                .where(same_id(EventEntity.entity_id, Entity.id))
                .correlate(Entity)
                .exists()
            )
        self._queries: dict[str, Any] = {
            "articles": published(Article),
            "sections": published(ArticleSection),
            "chunks": chunks,
            "events": events,
            "types": select(EntityType).where(
                entities.with_only_columns(Entity.entity_type_id)
                .where(same_id(Entity.entity_type_id, EntityType.id))
                .correlate(EntityType)
                .exists(),
                or_(
                    same_id(EntityType.data_source_id, partition),
                    EntityType.data_source_id.is_(None),
                ),
            ),
            "entities": entities,
            "event_entities": links,
        }

    async def validate(self, expected: Mapping[str, Sequence[int]] | None = None) -> None:
        """Check partition identity, document visibility and optional per-document counts."""
        if not self.articles or not await _active_partition(self.session, self.partition):
            raise ValidationError("Partition has no active inputs")
        visible = await self.session.scalar(
            self._queries["articles"].with_only_columns(func.count(Article.id))
        )
        if visible != len(self.articles):
            raise ValidationError("Partition is missing published articles")
        if expected is not None:
            if self.articles != expected.keys():
                raise ValidationError("Unexpected partition inputs")
            for index, kind in enumerate(("chunks", "events")):
                owner = _MODELS[kind].source_id
                query = self._queries[kind].with_only_columns(owner, func.count()).group_by(owner)
                counts = {row[0]: row[1] for row in await self.session.execute(query)}
                if any(counts.get(key, 0) != item[index] for key, item in expected.items()):
                    raise ValidationError(f"Partition has incomplete {kind}")
        self._validated = True

    async def _ensure_visible(self) -> None:
        if not self._validated:
            await self.validate()

    async def count(self, kind: str) -> int:
        await self._ensure_visible()
        query = self._queries[kind]
        return int(
            await self.session.scalar(query.with_only_columns(func.count(_MODELS[kind].id))) or 0
        )

    async def unlinked_event_count(self) -> int:
        await self._ensure_visible()
        return int(
            await self.session.scalar(self._unlinked.with_only_columns(func.count(SourceEvent.id)))
            or 0
        )

    async def id_batches(self, kind: str) -> AsyncIterator[list[str]]:
        await self._ensure_visible()
        query = self._queries[kind].with_only_columns(_MODELS[kind].id)
        rows = await self.session.stream_scalars(query.execution_options(yield_per=_BATCH))
        try:
            async for batch in rows.partitions(_BATCH):
                yield list(batch)
        finally:
            await rows.close()

    def _event_depths(self) -> Any:
        """Walk only retained edges, independent of record order or stored depths."""
        events = (
            self._queries["events"]
            .with_only_columns(SourceEvent.id, SourceEvent.parent_id)
            .cte("visible_event_keys")
        )
        dialect = self.session.get_bind().dialect
        if dialect.name == "sqlite" and (dialect.server_version_info or ()) >= (3, 35, 0):
            # Otherwise the recursive step can repeat the publication and link
            # checks for every ancestor. Keep only the two keys in the work table.
            events = events.prefix_with("MATERIALIZED", dialect="sqlite")
            # prefix_with clones the CTE. An anonymous label on that clone can
            # collide with a later subquery when Python reuses the original id.
            parent = select(events.c.id).subquery("visible_parent_keys")
        else:
            parent = events.alias("visible_parent_keys")
        roots = (
            select(events.c.id, literal(0).label("depth"))
            .select_from(events.outerjoin(parent, same_id(parent.c.id, events.c.parent_id)))
            .where(parent.c.id.is_(None))
            .cte("event_depths", recursive=True)
        )
        return roots.union_all(
            select(events.c.id, roots.c.depth + 1).select_from(
                roots.join(events, same_id(events.c.parent_id, roots.c.id))
            )
        )

    def _projection(self, kind: str, peers: bool) -> Any:
        model = _MODELS[kind]
        query = self._queries[kind].with_only_columns(*model.__table__.c)
        if kind == "chunks":
            return query.order_by(model.article_id, model.rank, model.id)
        elif kind == "events":
            parent = aliased(SourceEvent)
            query = query.outerjoin(
                parent,
                and_(
                    same_id(parent.id, SourceEvent.parent_id),
                    same_id(parent.data_source_id, self.partition),
                ),
            ).add_columns(parent.id.label("_parent_key"))
            depths = self._event_depths()
            query = query.outerjoin(depths, same_id(depths.c.id, SourceEvent.id)).add_columns(
                depths.c.depth.label("_depth")
            )
            if peers:
                query = query.add_columns(parent.extra_data.label("parent_extra_data"))
            # A valid key alone cannot prove that an event references its own
            # published chunk. This also catches links to retired generations.
            query = query.outerjoin(
                SourceChunk,
                and_(
                    same_id(SourceChunk.id, SourceEvent.chunk_id),
                    same_id(SourceChunk.data_source_id, SourceEvent.data_source_id),
                    same_id(SourceChunk.source_id, SourceEvent.source_id),
                    or_(
                        same_id(SourceChunk.generation_id, SourceEvent.generation_id),
                        and_(
                            SourceChunk.generation_id.is_(None), SourceEvent.generation_id.is_(None)
                        ),
                    ),
                ),
            ).add_columns(SourceChunk.id.label("_chunk"))
        elif kind == "event_entities":
            query = query.outerjoin(
                Entity,
                and_(
                    same_id(Entity.id, EventEntity.entity_id),
                    same_id(Entity.data_source_id, self.partition),
                ),
            ).add_columns(Entity.id.label("_entity"))
            if peers:
                query = query.join(
                    SourceEvent, same_id(SourceEvent.id, EventEntity.event_id)
                ).add_columns(
                    SourceEvent.title.label("event_title"),
                    SourceEvent.extra_data.label("event_extra_data"),
                    Entity.name.label("entity_name"),
                )
            return query.order_by(model.event_id, model.entity_id, model.id)
        return query.order_by(model.id)

    async def rows(self, kind: str, *, peers: bool = False) -> AsyncIterator[Record]:
        """Stream detached rows, optionally including parent metadata and edge labels."""
        await self._ensure_visible()
        query = self._projection(kind, peers)
        records = await self.session.stream(query.execution_options(yield_per=_BATCH))
        try:
            async for item in records.mappings():
                row = dict(item)
                _binding(kind, row)
                if kind == "events":
                    if row.pop("_parent_key") != row["parent_id"] and not self.linked_events_only:
                        raise ValidationError("Partition has a dangling parent reference")
                    row["level"] = row.pop("_depth")
                    if row["level"] is None:
                        raise ValidationError("Partition has a cyclic event hierarchy")
                    if row["level"] == 0 and row["parent_id"] is not None:
                        row["parent_id"] = None
                        if peers:
                            row["parent_extra_data"] = None
                    if row.pop("_chunk") != row["chunk_id"]:
                        raise ValidationError("Partition has a dangling chunk reference")
                elif kind == "event_entities" and row.pop("_entity") != row["entity_id"]:
                    raise ValidationError("Partition references a missing or cross-source entity")
                yield row
        finally:
            await records.close()

    async def snapshot(self) -> AsyncIterator[tuple[str, list[Record]]]:
        """Export a closed graph in dependency order. Discard the stream on error."""
        graph = _Graph()
        for kind in PARTITION_KINDS:
            batch: list[Record] = []
            async for row in self.rows(kind):
                graph.observe(kind, row)
                batch.append(row)
                if len(batch) == _BATCH:
                    yield kind, batch
                    batch = []
            if batch:
                yield kind, batch
        graph.finish()


class _Graph:
    """Keep only keys and ownership needed for cross-batch reference checks."""

    def __init__(self) -> None:
        self.keys: KeyMap = {kind: {} for kind in PARTITION_KINDS}
        self.parents: set[str] = set()
        self.partition: str | None = None

    def observe(self, kind: str, row: Record) -> None:
        _binding(kind, row)
        if (source := row.get("data_source_id")) is not None:
            if self.partition is None:
                self.partition = source
            elif self.partition != source:
                raise ValidationError("Partition graph contains multiple owners")
        key = row["id"]
        owner = row.get("article_id") or row.get("source_id") or ""
        if not key or key in self.keys[kind]:
            raise ValidationError("Missing or duplicate partition key")
        self.keys[kind][key] = owner
        for field, target in _TARGETS.items():
            if (value := row.get(field)) is None:
                continue
            if field == "parent_id":
                self.parents.add(value)
            elif value not in self.keys[target]:
                raise ValidationError(f"Partition has a dangling {target} reference")
            elif field == "chunk_id" and self.keys["chunks"][value] != owner:
                raise ValidationError("Partition has a cross-article chunk reference")
        if kind == "chunks" and row.get("generation_id"):
            if any(self.keys["sections"].get(ref) != owner for ref in row.get("references") or ()):
                raise ValidationError("Partition has a dangling section reference")

    def finish(self) -> None:
        if not self.parents <= self.keys["events"].keys():
            raise ValidationError("Partition has a dangling parent reference")


class PartitionConflict(ValidationError):
    """The proposed private installation does not match persisted rows."""


async def _datetime_units(session: AsyncSession) -> dict[str, dict[str, int]]:
    """Compare timezone-naive columns at their stored resolution in microseconds."""
    units = {
        kind: {
            column.name: 1
            for column in model.__table__.c
            if isinstance(column.type, DateTime) and not column.type.timezone
        }
        for kind, model in _MODELS.items()
    }
    if session.get_bind().dialect.name not in {"mysql", "mariadb"}:
        return units
    kinds = {model.__table__.name: kind for kind, model in _MODELS.items()}
    query = text(
        "SELECT table_name, column_name, datetime_precision FROM information_schema.columns "
        "WHERE table_schema = DATABASE() AND table_name IN :tables AND data_type = 'datetime'"
    ).bindparams(bindparam("tables", expanding=True))
    for table, column, digits in await session.execute(query, {"tables": tuple(kinds)}):
        units[kinds[table]][column] = 10 ** (6 - int(digits))
    return units


def _stored_time(value: datetime, unit: int) -> datetime:
    # Preserve wall time as in existing archives. Truncate before binding so
    # MySQL's TIME_TRUNCATE_FRACTIONAL cannot change the outcome on replay.
    return value.replace(tzinfo=None, microsecond=value.microsecond // unit * unit)


def _matches_field(stored: Any, value: Any, unit: int | None) -> bool:
    if unit is None or not isinstance(value, datetime) or not isinstance(stored, datetime):
        return stored == value
    truncated = _stored_time(value, unit)
    # Older imports let the server round half up, including across midnight.
    return stored == truncated or (
        2 * (value.microsecond % unit) >= unit
        and stored - truncated == timedelta(microseconds=unit)
    )


class PartitionWriter:
    """Bulk-load an unpublished graph in dependency order.

    The caller owns the transaction and must flush before committing each
    checkpoint. On replay, feed the same records from the beginning. A prefix
    is acknowledged only after comparing the stored keys and supplied fields.
    """

    def __init__(self, session: AsyncSession, partition: str):
        if not partition or partition != partition.strip() or len(partition) > 36:
            raise ValidationError("Invalid partition ID")
        self.session = session
        self.partition = partition
        self._pending: dict[str, list[Record]] = {}
        self._remaining = dict.fromkeys(PARTITION_KINDS, 0)
        self._replayed: dict[str, set[str]] = {}
        self._deferred_parents: set[str] = set()
        self._time_units: dict[str, dict[str, int]] = {}
        self._reserved = False

    async def reserve(
        self,
        name: str,
        description: str | None = None,
        *,
        replay: bool = False,
    ) -> dict[str, int]:
        """Reserve by insertion. Explicit replay may reuse a private, unmanaged target."""
        if self._reserved:
            raise ValidationError("Partition already reserved")
        if (
            await self.session.scalar(
                select(SAGSourceManifest.source_id)
                .where(same_id(SAGSourceManifest.data_source_id, self.partition))
                .limit(1)
            )
            is not None
        ):
            raise PartitionConflict("Refusing to write a managed partition")
        marker = await self.session.get(SAGDataSourceManifest, self.partition)
        if marker is not None and (not marker.active or marker.data_source_id != self.partition):
            raise PartitionConflict("Refusing to write an inactive partition")
        source = await self.session.get(DataSource, self.partition) if replay else None
        if source is None:
            await self.session.execute(
                insert(cast(Table, DataSource.__table__)),
                {
                    "id": self.partition,
                    "name": name[:100],
                    "description": description,
                },
            )
        else:
            if source.id != self.partition:
                raise PartitionConflict("Ambiguous partition ID")
            # Count tombstones too. A deletion after a checkpoint must conflict
            # even when a replay omits that event from the supplied records.
            for kind, model in _MODELS.items():
                query = _partition_rows(kind, self.partition).with_only_columns(
                    func.count(model.id)
                )
                self._remaining[kind] = int(await self.session.scalar(query) or 0)
            if not any(self._remaining.values()):
                source.name, source.description = name[:100], description
                await self.session.flush()
        self._time_units = await _datetime_units(self.session)
        self._reserved = True
        return self._remaining.copy()

    async def add(self, kind: str, **fields: Any) -> None:
        """Supply local primary keys and typed fields. Parent edges may be deferred."""
        if not self._reserved:
            raise ValidationError("Reserve a private partition before writing")
        table = _MODELS[kind].__table__
        if not fields.get("id") or fields.keys() - set(table.c.keys()):
            raise ValidationError("Unexpected partition record")
        if "data_source_id" in table.c:
            if fields.setdefault("data_source_id", self.partition) != self.partition:
                raise ValidationError("Cross-partition write")
        if "generation_id" in table.c and fields.setdefault("generation_id", None) is not None:
            raise ValidationError("Cannot insert a managed generation")
        if kind == "events" and fields.get("status") == "DELETED":
            raise ValidationError("Cannot import a deleted event")
        _binding(kind, fields)
        rows = self._pending.setdefault(kind, [])
        if rows and fields.keys() != rows[0].keys():
            await self.flush()
            rows = self._pending.setdefault(kind, [])
        rows.append(fields)
        if len(rows) == _BATCH:
            await self.flush()

    async def _consume_prefix(self, kind: str, batch: list[Record]) -> None:
        expected = {row["id"]: row for row in batch}
        # Counting the same saved row twice could conceal an unrelated row.
        seen = self._replayed.setdefault(kind, set())
        if len(expected) != len(batch) or not seen.isdisjoint(expected):
            raise PartitionConflict(f"Partition {kind} prefix contains duplicate keys")
        query = _partition_rows(kind, self.partition).where(_MODELS[kind].id.in_(tuple(expected)))
        if kind == "events":
            query = query.where(SourceEvent.not_deleted())
        stored = (await self.session.execute(query)).mappings().all()
        units = self._time_units.get(kind, {})
        conflict = f"Partition {kind} prefix does not match the saved import plan"
        if len(stored) != len(batch):
            raise PartitionConflict(conflict)
        for row in stored:
            fields = expected.get(row["id"])
            if fields is None:
                raise PartitionConflict(conflict)
            # A null or omitted parent is a placeholder until finish(parents).
            if (
                kind == "events"
                and fields.get("parent_id") is None
                and row["parent_id"] is not None
            ):
                self._deferred_parents.add(row["id"])
                fields = {k: v for k, v in fields.items() if k != "parent_id"}
            if any(
                not _matches_field(row[key], value, units.get(key)) for key, value in fields.items()
            ):
                raise PartitionConflict(conflict)
        self._remaining[kind] -= len(batch)
        if self._remaining[kind]:
            seen.update(expected)
        else:
            del self._replayed[kind]

    async def _validate_links(self, kind: str, rows: list[Record]) -> None:
        for field, target in _TARGETS.items():
            if kind == "events" and field == "parent_id":
                preceding: set[str] = set()
                ids = set()
                for row in rows:
                    if (parent := row.get(field)) is not None and parent not in preceding:
                        ids.add(parent)
                    preceding.add(row["id"])
            else:
                ids = {item[field] for item in rows if item.get(field) is not None}
            if not ids:
                continue
            model = _MODELS[target]
            query = _partition_rows(target, self.partition).where(model.id.in_(ids))
            if field == "chunk_id":
                chunks = {
                    row[0]: row[1]
                    for row in await self.session.execute(
                        query.with_only_columns(SourceChunk.id, SourceChunk.source_id)
                    )
                }
                if any(
                    row.get(field) is not None and chunks.get(row[field]) != row["source_id"]
                    for row in rows
                ):
                    raise ValidationError("Partition has a dangling chunk reference")
            elif set(await self.session.scalars(query.with_only_columns(model.id))) != ids:
                raise ValidationError(f"Partition has a dangling {target} reference in {kind}")

    async def flush(self) -> None:
        for kind, rows in self._pending.items():
            size = min(self._remaining[kind], len(rows))
            if size:
                await self._consume_prefix(kind, rows[:size])
            if size != len(rows):
                pending = rows[size:]
                await self._validate_links(kind, pending)
                for key, unit in self._time_units.get(kind, {}).items():
                    for row in pending:
                        if isinstance(value := row.get(key), datetime):
                            row[key] = _stored_time(value, unit)
                await self.session.execute(insert(_MODELS[kind].__table__), pending)
        self._pending.clear()

    async def finish(self, parents: Iterable[tuple[str, str]] = ()) -> None:
        """Seal a complete prefix and connect forward event references."""
        if not self._reserved:
            raise ValidationError("Reserve a private partition before writing")
        await self.flush()
        if any(self._remaining.values()):
            raise PartitionConflict("Partition does not match the saved import plan")
        links = iter(parents)
        while pairs := list(islice(links, _BATCH)):
            ids = {key for pair in pairs for key in pair}
            query = _partition_rows("events", self.partition).where(SourceEvent.id.in_(ids))
            rows = await self.session.execute(
                query.with_only_columns(SourceEvent.id, SourceEvent.parent_id)
            )
            saved = {row[0]: row[1] for row in rows}
            if saved.keys() != ids:
                raise ValidationError("Partition has a dangling parent reference")
            updates = []
            for child, parent in pairs:
                if saved[child] is None:
                    updates.append({"child": child, "parent": parent})
                    saved[child] = parent
                elif saved[child] != parent:
                    raise PartitionConflict("Partition parent does not match the saved import plan")
                self._deferred_parents.discard(child)
            if not updates:
                continue
            await self.session.execute(
                update(cast(Table, SourceEvent.__table__))
                .where(
                    same_id(SourceEvent.id, bindparam("child")),
                    same_id(SourceEvent.data_source_id, self.partition),
                )
                .values(parent_id=bindparam("parent"), updated_time=SourceEvent.updated_time),
                updates,
            )
        if self._deferred_parents:
            raise PartitionConflict("Partition replay omitted saved parent links")
        self._reserved = False


def _references(value: Any, ids: KeyMap) -> Any:
    if isinstance(value, list):
        return [_references(item, ids) for item in value]
    if isinstance(value, dict):
        return {key: _references(item, ids) for key, item in value.items()}
    if isinstance(value, str):
        return ids["sections"].get(value, ids["chunks"].get(value, value))
    return value


def _restore_row(kind: str, original: Record, ids: KeyMap, partition: str) -> Record:
    """Decode format-1 JSON values as well as native engine records."""
    row = original.copy()
    for column in _MODELS[kind].__table__.c:
        value = row.get(column.name)
        if isinstance(value, str) and isinstance(column.type, DateTime):
            row[column.name] = datetime.fromisoformat(value)
        elif value is not None and isinstance(column.type, Numeric):
            row[column.name] = Decimal(str(value))
    row["id"] = ids[kind][row["id"]]
    if "data_source_id" in row:
        row["data_source_id"] = partition
    if "generation_id" in row:
        # Restored articles are complete unmanaged publications. Copying
        # generation IDs without their operation ledger would hide them.
        row["generation_id"] = None
    if kind == "articles":
        extra = row.get("extra_data") or {}
        pipeline = extra.get("sag_pipeline")
        if isinstance(pipeline, dict):
            row["extra_data"] = {**extra, "sag_pipeline": {**pipeline, "generation_id": None}}
    if kind == "types" and not row.get("article_id"):
        row.update(scope="source", is_default=False)
    if kind in ("chunks", "events"):
        row["references"] = _references(row.get("references"), ids)
    for field, target in _TARGETS.items():
        if row.get(field) is not None:
            row[field] = ids[target][row[field]]
    return row


async def restore_partition(
    session: AsyncSession,
    partition: str,
    name: str,
    counts: Mapping[str, int],
    keys: AsyncIterable[tuple[str, str]],
    batches: AsyncIterable[tuple[str, Sequence[Record]]],
) -> KeyMap:
    """Clone a snapshot under fresh IDs, preserving no shared mutable defaults.

    The caller supplies the archive's key inventory independently of its rows.
    Use one transaction and roll it back on any validation or insertion error.
    """
    ids: KeyMap = {kind: {} for kind in PARTITION_KINDS}
    async for kind, key in keys:
        if kind not in ids or not key or key in ids[kind]:
            raise ValidationError("Unexpected partition key")
        ids[kind][key] = str(uuid4())
    if {kind: len(mapping) for kind, mapping in ids.items()} != counts:
        raise ValidationError("Incomplete partition graph")

    writer = PartitionWriter(session, partition)
    await writer.reserve(name)
    graph = _Graph()
    parents: list[tuple[str, str]] = []
    async for kind, batch in batches:
        for original in batch:
            if kind not in ids or original.get("id") not in ids[kind]:
                raise ValidationError("Record does not match partition key")
            graph.observe(kind, original)
            if original.get("parent_id") and original["parent_id"] not in ids["events"]:
                raise ValidationError("Partition has a dangling parent reference")
            row = _restore_row(kind, original, ids, partition)
            if kind == "events" and row.get("parent_id"):
                parents.append((row["id"], row["parent_id"]))
                row["parent_id"] = None
            await writer.add(kind, **row)
    graph.finish()
    if any(graph.keys[kind].keys() != ids[kind].keys() for kind in PARTITION_KINDS):
        raise ValidationError("Incomplete partition graph")
    await writer.finish(parents)
    return ids
