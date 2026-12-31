"""Optional indexes for bounded timeline and graph neighborhood queries."""

from __future__ import annotations

import logging
from collections.abc import Iterator

from sqlalchemy.engine.interfaces import ReflectedIndex
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from aimlab.sag._safe_error import safe_error_summary

log = logging.getLogger(__name__)

# Fixed SQL fragments keep these optimizations out of both ORM and required
# schema metadata. Attaching Index objects to shared tables leaks across engines.
_GRAPH_INDEXES = (
    (
        "idx_universe_event_timeline",
        "source_event",
        "data_source_id, start_time, created_time, id",
    ),
    (
        "idx_universe_event_category_timeline",
        "source_event",
        "data_source_id, category, start_time, created_time, id",
    ),
    (
        "idx_universe_entity_event_timeline",
        "event_entity",
        "entity_id, created_time, weight, event_id",
    ),
    ("idx_universe_event_entity_weight", "event_entity", "event_id, weight, entity_id"),
)
_EFFECTIVE_TIME_INDEXES = (
    (
        "idx_universe_event_effective_timeline",
        "source_event",
        "data_source_id, COALESCE(start_time, created_time), id",
    ),
    (
        "idx_universe_event_category_effective_timeline",
        "source_event",
        "data_source_id, category, COALESCE(start_time, created_time), id",
    ),
)


def _missing_query_indexes(
    dialect: str, existing: dict[str, list[ReflectedIndex]]
) -> Iterator[tuple[str, str]]:
    if dialect not in {"sqlite", "postgresql", "mysql", "dm"}:
        return

    # MySQL and OceanBase share a dialect. Functional indexes on the event
    # timestamps can break inserts with MySQL error 3751.
    expressions = dialect in {"sqlite", "postgresql"}
    indexes = _GRAPH_INDEXES + (_EFFECTIVE_TIME_INDEXES if expressions else ())
    guard = "IF NOT EXISTS " if expressions else ""
    for name, table, columns in indexes:
        if any(index["name"] == name for index in existing.get(table, ())):
            continue
        yield name, f"CREATE INDEX {guard}{name} ON {table} ({columns})"


async def create_query_indexes(
    engine: AsyncEngine, existing: dict[str, list[ReflectedIndex]]
) -> None:
    """Create optional indexes during explicit initialization only."""
    for name, ddl in _missing_query_indexes(engine.dialect.name, existing):
        try:
            async with engine.begin() as connection:
                await connection.exec_driver_sql(ddl)
        except SQLAlchemyError as exc:
            # Permission failures and concurrent creation must not invalidate
            # an otherwise compatible schema or abort the next transaction.
            log.warning("%s", safe_error_summary(exc, label=f"Could not create optional {name}"))
