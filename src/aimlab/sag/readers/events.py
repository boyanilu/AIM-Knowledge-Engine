"""Scoped event aggregates, timeline pagination and graph neighborhoods."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, NamedTuple

from sqlalchemy import and_, case, func, or_, select

from aimlab.sag.db.models import Entity, EventEntity, SourceEvent
from aimlab.sag.exceptions import InvalidInputError

from ._scope import PublishedQueries, any_id, check_limit, same_id

# Bound both result columns and bind parameters per statement on SQLite.
_BUCKET_BATCH_SIZE = 128


@dataclass(frozen=True, slots=True)
class TimeBucket:
    start: datetime
    end: datetime
    count: int


class Overview(NamedTuple):
    event_count: int
    entity_count: int
    relation_count: int
    category_counts: dict[str, int]
    time_buckets: list[TimeBucket]


class EventDetail(NamedTuple):
    id: str
    source_id: str
    title: str
    summary: str | None
    content: str | None
    category: str | None
    chunk_id: str | None
    start_time: datetime | None


class EntityDetail(NamedTuple):
    id: str
    name: str
    type: str
    description: str | None


class TimelineEvent(NamedTuple):
    id: str
    title: str
    summary: str | None
    category: str | None
    chunk_id: str | None
    start_time: datetime | None
    rank: int
    event_time: datetime


class TimelinePage(NamedTuple):
    rows: list[TimelineEvent]
    total: int
    first_ordinal: int
    has_more: bool


class EntityLink(NamedTuple):
    event_id: str
    entity_id: str
    weight: Decimal
    relation_description: str | None
    relation_total: int
    relation_rank: int
    name: str
    type: str
    entity_description: str | None


class EventLink(NamedTuple):
    event_id: str
    weight: Decimal
    relation_description: str | None
    title: str
    summary: str | None
    category: str | None
    chunk_id: str | None
    start_time: datetime | None
    event_time: datetime


class EventQueries(PublishedQueries):
    """Read events and relationships at the requested database cutoff."""

    def _interval_start(self, value: datetime) -> datetime | str:
        # SQLite stores CURRENT_TIMESTAMP without a fraction. Bind the shorter
        # spelling for >= and < so both it and the ORM's .000000 start here.
        if value.microsecond == 0 and self._session.get_bind().dialect.name == "sqlite":
            return value.replace(tzinfo=None).isoformat(" ")
        return value

    async def overview(
        self, *, buckets: int, categories: int, empty_category: str = ""
    ) -> Overview:
        if buckets <= 0 or categories < 0:
            raise InvalidInputError(
                "Expected a positive bucket count and a nonnegative category limit"
            )
        session = self._session
        event_time = func.coalesce(SourceEvent.start_time, SourceEvent.created_time)
        active_event = self._events()
        event_count, min_time, max_time = (
            await session.execute(
                select(
                    func.count(SourceEvent.id),
                    func.min(event_time),
                    func.max(event_time),
                ).where(active_event)
            )
        ).one()
        unique_relation_rows = (
            select(EventEntity.event_id, EventEntity.entity_id)
            .join(SourceEvent, same_id(SourceEvent.id, EventEntity.event_id))
            .join(Entity, same_id(Entity.id, EventEntity.entity_id))
            .where(same_id(Entity.data_source_id, SourceEvent.data_source_id), active_event)
            .distinct()
            .subquery()
        )
        entity_count, relation_count = (
            await session.execute(
                select(
                    func.count(func.distinct(unique_relation_rows.c.entity_id)), func.count()
                ).select_from(unique_relation_rows)
            )
        ).one()
        category_counts = {}
        if categories:
            category = func.coalesce(func.nullif(SourceEvent.category, ""), empty_category)
            category_rows = await session.execute(
                select(category, func.count(SourceEvent.id))
                .where(active_event)
                .group_by(category)
                .order_by(func.count(SourceEvent.id).desc(), category.asc())
                .limit(categories)
            )
            category_counts = {
                str(label or empty_category): int(count or 0) for label, count in category_rows
            }
        time_buckets: list[TimeBucket] = []
        if min_time is not None and max_time is not None:
            if max_time <= min_time:
                time_buckets.append(
                    TimeBucket(
                        start=min_time,
                        end=max_time,
                        count=int(event_count or 0),
                    )
                )
            else:
                # Round each boundary up to the first representable instant
                # in its bucket. Rounding the step instead can lose max_time.
                span_us = (max_time - min_time) // timedelta(microseconds=1)
                boundaries = [
                    min_time + timedelta(microseconds=(span_us * i + buckets - 1) // buckets)
                    for i in range(buckets + 1)
                ]
                starts = [self._interval_start(t) for t in boundaries[:-1]]
                for first in range(0, buckets, _BUCKET_BATCH_SIZE):
                    stop = min(first + _BUCKET_BATCH_SIZE, buckets)
                    # Restrict each batch to disjoint time ranges. Only the
                    # last range and its final bucket include max_time.
                    upper = event_time <= max_time if stop == buckets else event_time < starts[stop]
                    columns = []
                    for index in range(first, stop):
                        condition = event_time >= starts[index]
                        condition &= (
                            event_time <= max_time
                            if index == buckets - 1
                            else event_time < starts[index + 1]
                        )
                        columns.append(func.sum(case((condition, 1), else_=0)))
                    row = await session.execute(
                        select(*columns).where(active_event, event_time >= starts[first], upper)
                    )
                    time_buckets.extend(
                        TimeBucket(
                            start=boundaries[index],
                            end=boundaries[index + 1],
                            count=int(count or 0),
                        )
                        for index, count in enumerate(row.one(), start=first)
                    )
        return Overview(
            int(event_count or 0),
            int(entity_count),
            int(relation_count),
            category_counts,
            time_buckets,
        )

    async def entity_event_counts(
        self, entity_ids: Collection[str], *, as_of: datetime
    ) -> dict[str, int]:
        if not entity_ids:
            return {}
        stmt = (
            select(EventEntity.entity_id, func.count(func.distinct(EventEntity.event_id)))
            .join(SourceEvent, same_id(SourceEvent.id, EventEntity.event_id))
            .join(Entity, same_id(Entity.id, EventEntity.entity_id))
            .where(
                any_id(EventEntity.entity_id, entity_ids),
                EventEntity.created_time <= as_of,
                same_id(Entity.data_source_id, SourceEvent.data_source_id),
                Entity.created_time <= as_of,
                self._events(as_of),
            )
            .group_by(EventEntity.entity_id)
        )
        return {str(key): int(n or 0) for key, n in await self._session.execute(stmt)}

    async def event(self, event_id: str, *, as_of: datetime | None = None) -> EventDetail | None:
        stmt = select(
            SourceEvent.id,
            SourceEvent.source_id,
            SourceEvent.title,
            SourceEvent.summary,
            SourceEvent.content,
            SourceEvent.category,
            SourceEvent.chunk_id,
            SourceEvent.start_time,
        ).where(same_id(SourceEvent.id, event_id), self._events(as_of, point=True))
        row = (await self._session.execute(stmt)).one_or_none()
        return EventDetail(*row) if row is not None else None

    async def entity(self, entity_id: str, *, as_of: datetime | None = None) -> EntityDetail | None:
        linked = (
            select(1)
            .select_from(EventEntity)
            .join(SourceEvent, same_id(SourceEvent.id, EventEntity.event_id))
            .where(
                same_id(EventEntity.entity_id, Entity.id),
                same_id(SourceEvent.data_source_id, Entity.data_source_id),
                self._events(as_of),
            )
        )
        stmt = select(Entity.id, Entity.name, Entity.type, Entity.description).where(
            same_id(Entity.id, entity_id)
        )
        if as_of is not None:
            linked = linked.where(EventEntity.created_time <= as_of)
            stmt = stmt.where(Entity.created_time <= as_of)
        row = (await self._session.execute(stmt.where(linked.exists()))).one_or_none()
        return EntityDetail(*row) if row is not None else None

    async def entity_links(
        self,
        event_ids: Collection[str],
        *,
        as_of: datetime,
        per_event: int,
        boundary: tuple[float, str] | None = None,
    ) -> list[EntityLink]:
        """Get each event's highest-weight entities, or continue a single event's page."""
        if not event_ids or per_event <= 0:
            return []
        # Deduplicate before ranking so the count and page describe the same factual pairs.
        unique_relations = (
            select(
                EventEntity.event_id.label("event_id"),
                EventEntity.entity_id.label("entity_id"),
                func.max(EventEntity.weight).label("weight"),
                func.max(EventEntity.description).label("relation_description"),
            )
            .select_from(EventEntity)
            .join(Entity, same_id(Entity.id, EventEntity.entity_id))
            .join(SourceEvent, same_id(SourceEvent.id, EventEntity.event_id))
            .where(
                self._events(as_of, point=True),
                any_id(EventEntity.event_id, event_ids),
                EventEntity.created_time <= as_of,
                same_id(Entity.data_source_id, SourceEvent.data_source_id),
                Entity.created_time <= as_of,
            )
            .group_by(EventEntity.event_id, EventEntity.entity_id)
            .subquery()
        )
        ranked_relations = select(
            unique_relations.c.event_id,
            unique_relations.c.entity_id,
            unique_relations.c.weight,
            unique_relations.c.relation_description,
            func.count().over(partition_by=unique_relations.c.event_id).label("relation_total"),
            func.row_number()
            .over(
                partition_by=unique_relations.c.event_id,
                order_by=(
                    unique_relations.c.weight.desc(),
                    unique_relations.c.entity_id.asc(),
                ),
            )
            .label("relation_rank"),
        ).subquery()
        edges = ranked_relations.c
        stmt = (
            select(
                edges.event_id,
                edges.entity_id,
                edges.weight,
                edges.relation_description,
                edges.relation_total,
                edges.relation_rank,
                Entity.name,
                Entity.type,
                Entity.description,
            )
            .join(Entity, same_id(Entity.id, edges.entity_id))
            .order_by(edges.event_id, edges.relation_rank)
        )
        if boundary is None:
            stmt = stmt.where(edges.relation_rank <= per_event)
        else:
            if len(event_ids) != 1:
                raise InvalidInputError("A relationship boundary requires exactly one event")
            last_weight, last_id = boundary
            stmt = stmt.where(
                or_(
                    edges.weight < last_weight,
                    and_(edges.weight == last_weight, edges.entity_id > last_id),
                )
            ).limit(per_event)
        return [EntityLink(*row) for row in await self._session.execute(stmt)]

    async def _page_order(self, count: Any, event_time: Any) -> tuple[int, Any]:
        """Count the scope and choose one key for sorting and cursor comparisons."""
        if self._session.get_bind().dialect.name != "sqlite":
            return int(await self._session.scalar(count) or 0), event_time

        # CURRENT_TIMESTAMP omits the ORM's .000000 suffix. Only mixed stores
        # need normalization. Keep the indexed COALESCE order otherwise.
        width = func.length(event_time)
        total, shortest, longest = (
            await self._session.execute(count.add_columns(func.min(width), func.max(width)))
        ).one()
        if shortest != longest:
            event_time = self._time_key(event_time)
        return int(total), event_time

    def _stored_time(self, event_id: str, as_of: datetime, order_time: Any) -> Any:
        return (
            select(order_time)
            .where(self._events(as_of, point=True), same_id(SourceEvent.id, event_id))
            .correlate(None)
            .scalar_subquery()
        )

    async def timeline(
        self,
        *,
        as_of: datetime,
        limit: int,
        older: bool = True,
        boundary: tuple[int, str] | None = None,
    ) -> TimelinePage:
        """Return canonical newest-to-oldest rows and their zero-based first ordinal."""
        if limit <= 0:
            raise InvalidInputError("Timeline page size must be positive")
        event_time = func.coalesce(SourceEvent.start_time, SourceEvent.created_time)
        scope = self._events(as_of)
        count = select(func.count()).select_from(SourceEvent).where(scope)
        total, order_time = await self._page_order(count, event_time)

        def before(rank: int, event_id: str, *, older: bool) -> Any:
            start = end = self._stored_time(event_id, as_of, order_time)
            if order_time is not event_time:
                # Keep the range predicate on the raw index. For a whole second
                # the cursor spans both spellings; fractional times stay exact.
                end = func.substr(start.concat(".000000"), 1, 26)
            return and_(
                event_time <= end if older else event_time >= start,
                or_(
                    event_time < start if older else event_time > end,
                    SourceEvent.rank > rank if older else SourceEvent.rank < rank,
                    and_(
                        SourceEvent.rank == rank,
                        SourceEvent.id > event_id if older else SourceEvent.id < event_id,
                    ),
                ),
            )

        stmt = select(
            SourceEvent.id,
            SourceEvent.title,
            SourceEvent.summary,
            SourceEvent.category,
            SourceEvent.chunk_id,
            SourceEvent.start_time,
            SourceEvent.rank,
            event_time,
        )
        if boundary is not None:
            stmt = stmt.where(before(*boundary, older=older))
        # Give SQLite the tighter cursor bound before the scope's as_of bound.
        stmt = stmt.where(scope)
        if order_time is not event_time:
            # Use the raw index to restrict the sort to this page, including
            # all ties at its far boundary in either timestamp spelling.
            cutoff = await self._session.scalar(
                stmt.with_only_columns(event_time)
                .order_by(event_time.desc() if older else event_time.asc())
                .offset(limit)
                .limit(1)
            )
            if cutoff is not None:
                stmt = stmt.where(
                    event_time >= self._interval_start(cutoff) if older else event_time <= cutoff
                )
        ordering = (
            (order_time.desc(), SourceEvent.rank.asc(), SourceEvent.id.asc())
            if older
            else (order_time.asc(), SourceEvent.rank.desc(), SourceEvent.id.desc())
        )
        result = await self._session.execute(stmt.order_by(*ordering).limit(limit + 1))
        rows = [TimelineEvent(*row) for row in result]
        page = rows[:limit]
        if not older:
            page.reverse()
        ordinal = 0
        if page and (boundary is not None or not older):
            head = page[0]
            ordinal = int(
                await self._session.scalar(
                    count.where(before(head.rank or 0, head.id, older=False))
                )
                or 0
            )
        return TimelinePage(page, total, ordinal, len(rows) > limit)

    async def events_for_entity(
        self,
        entity_id: str,
        *,
        as_of: datetime,
        limit: int,
        after: datetime | None = None,
        before: datetime | None = None,
        boundary: tuple[float, str] | None = None,
    ) -> tuple[int, list[EventLink]]:
        """Return total visible events in an inclusive interval and an adjacent keyset page."""
        check_limit(limit)
        event_time = func.coalesce(SourceEvent.start_time, SourceEvent.created_time)
        pairs = (
            select(
                EventEntity.event_id,
                func.max(EventEntity.weight).label("weight"),
                func.max(EventEntity.description).label("description"),
            )
            .where(same_id(EventEntity.entity_id, entity_id), EventEntity.created_time <= as_of)
            .group_by(EventEntity.event_id)
            .subquery()
        )
        stmt = (
            select(
                pairs.c.event_id,
                pairs.c.weight,
                pairs.c.description,
                SourceEvent.title,
                SourceEvent.summary,
                SourceEvent.category,
                SourceEvent.chunk_id,
                SourceEvent.start_time,
                event_time.label("event_time"),
            )
            .select_from(pairs)
            .join(SourceEvent, same_id(SourceEvent.id, pairs.c.event_id))
            .join(
                Entity,
                and_(
                    same_id(Entity.id, entity_id),
                    same_id(Entity.data_source_id, SourceEvent.data_source_id),
                ),
            )
            .where(self._events(as_of), Entity.created_time <= as_of)
        )
        if after is not None:
            stmt = stmt.where(event_time >= self._interval_start(after))
        if before is not None:
            stmt = stmt.where(event_time <= before)
        count, order_time = await self._page_order(stmt.with_only_columns(func.count()), event_time)
        if boundary is not None:
            last_weight, last_id = boundary
            last_time = self._stored_time(last_id, as_of, order_time)
            stmt = stmt.where(
                or_(
                    order_time < last_time,
                    and_(order_time == last_time, pairs.c.weight < last_weight),
                    and_(
                        order_time == last_time,
                        pairs.c.weight == last_weight,
                        pairs.c.event_id < last_id,
                    ),
                )
            )
        stmt = stmt.order_by(
            order_time.desc(), pairs.c.weight.desc(), pairs.c.event_id.desc()
        ).limit(limit)
        return count, [EventLink(*row) for row in await self._session.execute(stmt)]
