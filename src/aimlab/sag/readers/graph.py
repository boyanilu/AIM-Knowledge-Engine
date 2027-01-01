"""Graph candidates, scoped entity heat and factual associations."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from datetime import datetime
from decimal import Decimal
from typing import NamedTuple

from sqlalchemy import and_, case, func, literal, or_, select

from aimlab.sag.db.models import Entity, EventEntity, SourceEvent

from ._scope import PublishedQueries, any_id, check_limit, literal_match, same_id


class GraphEvent(NamedTuple):
    id: str
    data_source_id: str
    source_id: str
    title: str
    summary: str | None
    content: str | None
    category: str | None
    rank: int
    parent_id: str | None
    chunk_id: str | None
    start_time: datetime | None


class RankedEntity(NamedTuple):
    id: str
    name: str
    type: str
    description: str | None
    heat: int


class Association(NamedTuple):
    event_id: str
    entity_id: str
    weight: Decimal
    description: str | None
    name: str
    type: str
    entity_description: str | None


class EventText(NamedTuple):
    title: str
    summary: str | None
    content: str | None


def _event_columns(*, with_content: bool):
    return (
        SourceEvent.id,
        SourceEvent.data_source_id,
        SourceEvent.source_id,
        SourceEvent.title,
        SourceEvent.summary,
        SourceEvent.content if with_content else literal(None).label("content"),
        SourceEvent.category,
        SourceEvent.rank,
        SourceEvent.parent_id,
        SourceEvent.chunk_id,
        SourceEvent.start_time,
    )


class GraphQueries(PublishedQueries):
    """Apply the caller's per-partition allowlist and current publication before ranking."""

    async def candidates(
        self,
        *,
        chunks: Mapping[str, Collection[str]],
        events: Mapping[str, Collection[str]],
        limit: int,
        per_chunk: int,
    ) -> list[GraphEvent]:
        """Hydrate direct event matches and bounded evidence from each matching chunk."""
        check_limit(limit)
        filters = [
            and_(same_id(SourceEvent.data_source_id, partition), any_id(column, ids))
            for column, keys in ((SourceEvent.chunk_id, chunks), (SourceEvent.id, events))
            for partition, ids in keys.items()
            if ids and partition in self._sources
        ]
        if not filters:
            return []
        chunk_rank = (
            func.row_number()
            .over(
                partition_by=(SourceEvent.data_source_id, SourceEvent.chunk_id),
                order_by=(SourceEvent.rank.asc(), SourceEvent.id.asc()),
            )
            .label("chunk_rank")
        )
        ranking = select(*_event_columns(with_content=True), chunk_rank).where(
            or_(*filters), self._events(point=True)
        )
        # DM loses the qualified window alias in a limited derived table
        # when the outer query also filters that rank. A CTE keeps the name.
        ranked = (
            ranking.cte() if self._session.get_bind().dialect.name == "dm" else ranking.subquery()
        )
        direct = {item_id for ids in events.values() for item_id in ids}
        condition = ranked.c.chunk_rank <= per_chunk
        if direct:
            condition = or_(condition, any_id(ranked.c.id, direct))
        stmt = (
            select(*(ranked.c[name] for name in GraphEvent._fields))
            .where(condition)
            .order_by(ranked.c.chunk_rank, ranked.c.rank, ranked.c.id)
            .limit(limit)
        )
        return [GraphEvent(*row) for row in await self._session.execute(stmt)]

    async def events_by_input(self, *, limit: int) -> tuple[int, list[GraphEvent]]:
        """Return scoped entity count and round-robin event samples across input documents."""
        check_limit(limit)
        scope = self._events()
        count = await self._session.scalar(
            select(func.count(func.distinct(EventEntity.entity_id)))
            .join(SourceEvent, same_id(SourceEvent.id, EventEntity.event_id))
            .join(Entity, same_id(Entity.id, EventEntity.entity_id))
            .where(scope, same_id(Entity.data_source_id, SourceEvent.data_source_id))
        )
        created_time = self._time_key(SourceEvent.created_time)
        position = (
            func.row_number()
            .over(
                partition_by=(SourceEvent.data_source_id, SourceEvent.source_id),
                order_by=(SourceEvent.rank.asc(), created_time.desc(), SourceEvent.id),
            )
            .label("position")
        )
        ranked = (
            select(
                *_event_columns(with_content=False), created_time.label("created_time"), position
            )
            .where(scope)
            .subquery()
        )
        stmt = (
            select(*(ranked.c[name] for name in GraphEvent._fields))
            .order_by(ranked.c.position.asc(), ranked.c.created_time.desc(), ranked.c.id)
            .limit(limit)
        )
        return int(count or 0), [GraphEvent(*row) for row in await self._session.execute(stmt)]

    async def associations(self, event_ids: Collection[str], *, limit: int) -> list[Association]:
        check_limit(limit)
        if not event_ids:
            return []
        stmt = (
            select(
                EventEntity.event_id,
                EventEntity.entity_id,
                EventEntity.weight,
                EventEntity.description,
                Entity.name,
                Entity.type,
                Entity.description.label("entity_description"),
            )
            .join(Entity, same_id(Entity.id, EventEntity.entity_id))
            .join(SourceEvent, same_id(SourceEvent.id, EventEntity.event_id))
            .where(
                any_id(EventEntity.event_id, event_ids),
                same_id(Entity.data_source_id, SourceEvent.data_source_id),
                self._events(point=True),
            )
            .order_by(
                EventEntity.weight.desc(), self._time_key(EventEntity.created_time), EventEntity.id
            )
            .limit(limit)
        )
        return [Association(*row) for row in await self._session.execute(stmt)]

    async def entities(
        self, *, limit: int, types: Collection[str] | None = None, name: str | None = None
    ) -> list[RankedEntity]:
        """Filter scoped entities by literal name and rank exact matches before substrings."""
        check_limit(limit)
        if not self._sources or not limit or (name is not None and not name.strip()):
            return []
        heat = (
            select(
                EventEntity.entity_id,
                SourceEvent.data_source_id,
                func.count(EventEntity.id).label("heat"),
            )
            .join(SourceEvent, same_id(SourceEvent.id, EventEntity.event_id))
            .where(self._events())
            .group_by(EventEntity.entity_id, SourceEvent.data_source_id)
            .subquery()
        )
        stmt = select(Entity.id, Entity.name, Entity.type, Entity.description, heat.c.heat).join(
            heat,
            and_(
                same_id(Entity.id, heat.c.entity_id),
                same_id(Entity.data_source_id, heat.c.data_source_id),
            ),
        )
        if types:
            stmt = stmt.where(Entity.type.in_(types))
        if name is not None:
            matches = await literal_match(self._session, Entity.name, name)
            # An absent name is common when searching several partitions in turn.
            # Skip the heat aggregation only on a miss. A match still needs the
            # full publication and input checks in the ranked query below.
            candidate = (
                select(literal(1))
                .select_from(Entity)
                .where(any_id(Entity.data_source_id, tuple(self._sources)), matches)
                .limit(1)
            )
            if await self._session.scalar(candidate) is None:
                return []
            exact = await literal_match(self._session, Entity.name, name, exact=True)
            stmt = stmt.where(matches).order_by(case((exact, 0), else_=1))
        # openGauss locale ordering can put lowercase first in a tie. Use the
        # same UTF-8 byte order as SQLite without changing case-insensitive matching.
        sort_name = (
            Entity.name.collate("C")
            if self._session.get_bind().dialect.driver == "async_gaussdb"
            else Entity.name
        )
        stmt = stmt.order_by(heat.c.heat.desc(), sort_name, Entity.id).limit(limit)
        return [RankedEntity(*row) for row in await self._session.execute(stmt)]

    async def context(self, entity_id: str, *, limit: int) -> list[EventText]:
        check_limit(limit)
        stmt = (
            select(SourceEvent.title, SourceEvent.summary, SourceEvent.content)
            .join(EventEntity, same_id(EventEntity.event_id, SourceEvent.id))
            .join(Entity, same_id(Entity.id, EventEntity.entity_id))
            .where(
                same_id(EventEntity.entity_id, entity_id),
                same_id(Entity.data_source_id, SourceEvent.data_source_id),
                self._events(),
            )
            .order_by(self._time_key(SourceEvent.created_time).desc(), SourceEvent.id)
            .limit(limit)
        )
        return [EventText(*row) for row in await self._session.execute(stmt)]
