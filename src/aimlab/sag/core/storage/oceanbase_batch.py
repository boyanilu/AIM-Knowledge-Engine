"""Opt-in batching for concurrent, independently scoped OceanBase entity queries."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError

from aimlab.sag.utils import get_logger

if TYPE_CHECKING:
    from aimlab.sag.config import OceanBaseConnectionConfig
    from aimlab.sag.core.adapters import VectorQuery
    from aimlab.sag.core.storage.oceanbase_store import OceanBaseVectorStore

_Rows = dict[str, list[dict[str, Any]]]
logger = get_logger("storage.oceanbase")


@dataclass(eq=False, repr=False)
class _Group:
    connection: OceanBaseConnectionConfig
    needle: str
    limit: int
    sources: list[str]
    result: asyncio.Future[_Rows | None]
    full: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class _Scope:
    capacity: int
    pending: list[_Group] = field(default_factory=list)
    active: bool = True


_current: ContextVar[_Scope | None] = ContextVar("oceanbase_entity_batch", default=None)


@contextmanager
def batch_oceanbase_entity_queries(*, concurrency: int) -> Iterator[None]:
    """Share full-text scans only within one concurrent, multi-source request.

    Enter before spawning source tasks. No source is read until its own search
    reaches the vector store. Completed results are never cached.
    """
    scope = _Scope(concurrency)
    token = _current.set(scope)
    try:
        yield
    finally:
        scope.active = False
        _current.reset(token)


async def batch_matches(
    store: OceanBaseVectorStore, request: VectorQuery
) -> list[dict[str, Any]] | None:
    """None leaves the normal per-source path in charge, including error handling."""
    scope = _current.get()
    if scope is None or not scope.active or scope.capacity < 2:
        return None
    f = request.filters
    if (
        not request.text
        or request.vector is not None
        or request.include_vectors
        or request.sort
        or request.distinct_field
        or request.text_fields != ("normalized_name^3", "name^2")
        or f is None
        or f.operator != "in"
        or f.field != "data_source_id"
        or f.children
        or not isinstance(f.value, tuple)
        or len(f.value) != 1
        or not isinstance(f.value[0], str)
        or not f.value[0].strip()
    ):
        return None
    source = f.value[0]
    connection = store.entity_batch_connection
    if connection is None:
        return None
    loop = asyncio.get_running_loop()
    for group in scope.pending:
        if (
            group.result.get_loop() is loop
            and group.needle == request.text
            and group.limit == request.limit
            and group.connection == connection
            and len(group.sources) < scope.capacity
        ):
            if source in group.sources:
                return None
            group.sources.append(source)
            if len(group.sources) == scope.capacity:
                group.full.set()
            try:
                rows = await asyncio.shield(group.result)
            finally:
                if group in scope.pending:
                    group.sources.remove(source)
            return rows[source] if rows is not None else None

    group = _Group(
        connection.model_copy(deep=True),
        request.text,
        request.limit,
        [source],
        loop.create_future(),
    )
    scope.pending.append(group)
    rows = None
    try:
        # Start immediately when full. A bounded wait also covers staggered
        # arrivals, including readers that never attempt an entity lookup.
        # The leader owns the query for the lifetime of its own lease.
        try:
            async with asyncio.timeout(0.050):
                await group.full.wait()
        except TimeoutError:
            pass
        scope.pending.remove(group)
        if scope.active and len(group.sources) > 1:
            try:
                rows = await store.entity_matches_by_source(
                    group.needle, group.limit, group.sources
                )
            except SQLAlchemyError:
                logger.warning("OceanBase grouped entity query failed, retrying per source")
        return rows[source] if rows is not None else None
    finally:
        if group in scope.pending:
            scope.pending.remove(group)
        # Leader cancellation or failure wakes every sibling for an independent read.
        group.result.set_result(rows)
