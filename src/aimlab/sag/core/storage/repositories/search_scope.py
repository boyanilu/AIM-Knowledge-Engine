"""Request-local search filters shared by repository and relational recall paths."""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import (
    String,
    Text,
    TupleType,
    and_,
    bindparam,
    cast,
    false,
    func,
    or_,
    select,
    text,
    tuple_,
    type_coerce,
)
from sqlalchemy.dialects.mysql import BINARY
from sqlalchemy.dialects.postgresql import ARRAY

from aimlab.sag.core.adapters import Filter
from aimlab.sag.core.adapters.models import _GenerationPairs, _PartitionGroups

_KEY = String().with_variant(BINARY(), "mysql", "mariadb")


@dataclass(frozen=True, slots=True)
class RepositorySearchScope:
    data_source_ids: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    source_types: tuple[str, ...] = ()
    start_time: datetime | None = None
    end_time: datetime | None = None


@dataclass(frozen=True, slots=True)
class ActiveGeneration:
    data_source_id: str
    source_id: str
    generation_id: str


@dataclass(frozen=True, slots=True)
class ActiveGenerationScope:
    """Manifest snapshot used consistently by all recall paths in one request."""

    data_source_ids: tuple[str, ...]
    generations: tuple[ActiveGeneration, ...] = ()
    managed_sources: tuple[tuple[str, str], ...] = ()
    inactive_data_source_ids: tuple[str, ...] = ()
    revisions: tuple[tuple[str, int], ...] = ()
    sql_dialect: str = ""


async def resolve_active_generations(
    session: Any,
    data_source_ids: tuple[str, ...],
    source_ids: tuple[str, ...] = (),
) -> ActiveGenerationScope:
    """Capture the manifest visibility used by public search and extraction recall."""
    from aimlab.sag.db import SAGDataSourceManifest, SAGSourceManifest

    statement = select(SAGSourceManifest).where(
        source_id_predicate(SAGSourceManifest.data_source_id, data_source_ids)
    )
    if source_ids:
        statement = statement.where(source_id_predicate(SAGSourceManifest.source_id, source_ids))
    manifests = list((await session.scalars(statement)).all())
    data_manifests = list(
        (
            await session.scalars(
                select(SAGDataSourceManifest).where(
                    source_id_predicate(SAGDataSourceManifest.data_source_id, data_source_ids)
                )
            )
        ).all()
    )
    return ActiveGenerationScope(
        data_source_ids=tuple(data_source_ids),
        sql_dialect=session.get_bind().dialect.name,
        generations=tuple(
            ActiveGeneration(
                data_source_id=str(row.data_source_id),
                source_id=str(row.source_id),
                generation_id=str(row.active_generation_id),
            )
            for row in manifests
            if row.status == "ready" and row.active_generation_id is not None
        ),
        managed_sources=tuple((str(row.data_source_id), str(row.source_id)) for row in manifests),
        inactive_data_source_ids=tuple(
            str(row.data_source_id) for row in data_manifests if not row.active
        ),
        revisions=tuple(
            (
                data_source_id,
                next(
                    (
                        int(row.revision or 0)
                        for row in data_manifests
                        if str(row.data_source_id) == data_source_id
                    ),
                    0,
                ),
            )
            for data_source_id in data_source_ids
        ),
    )


_search_scope_var: ContextVar[RepositorySearchScope | None] = ContextVar(
    "aimlab_sag_repository_search_scope", default=None
)
_active_generation_scope_var: ContextVar[ActiveGenerationScope | None] = ContextVar(
    "aimlab_sag_active_generation_scope", default=None
)


def set_search_scope(scope: RepositorySearchScope) -> Token[RepositorySearchScope | None]:
    return _search_scope_var.set(scope)


def reset_search_scope(token: Token[RepositorySearchScope | None]) -> None:
    _search_scope_var.reset(token)


def get_search_scope() -> RepositorySearchScope | None:
    return _search_scope_var.get()


def set_active_generation_scope(
    scope: ActiveGenerationScope,
) -> Token[ActiveGenerationScope | None]:
    return _active_generation_scope_var.set(scope)


def reset_active_generation_scope(token: Token[ActiveGenerationScope | None]) -> None:
    _active_generation_scope_var.reset(token)


def get_active_generation_scope() -> ActiveGenerationScope | None:
    return _active_generation_scope_var.get()


def active_generation_vector_filter(scope: ActiveGenerationScope) -> Filter:
    """Build the visibility filter for one manifest snapshot before vector ranking."""
    inactive = set(scope.inactive_data_source_ids)
    managed_by_source: dict[str, set[str]] = {}
    for data_source_id, source_id in scope.managed_sources:
        managed_by_source.setdefault(data_source_id, set()).add(source_id)

    # Keep direct comparisons for short lists. Group across partitions before
    # repeated ORs dominate LanceDB and pgvector scans or hit ES clause limits.
    compact = len(scope.generations) > 32
    active: dict[str, list[tuple[str, str]]] = {}
    branches: list[Filter] = []
    for item in scope.generations:
        if item.data_source_id in inactive:
            continue
        if compact:
            active.setdefault(item.data_source_id, []).append((item.source_id, item.generation_id))
        else:
            branches.append(
                Filter.all(
                    Filter.eq("data_source_id", item.data_source_id),
                    Filter.eq("source_id", item.source_id),
                    Filter.eq("generation_id", item.generation_id),
                )
            )
    partitions = _PartitionGroups(
        Filter.all(Filter.eq("data_source_id", partition), _GenerationPairs.matching(pairs))
        for partition, pairs in active.items()
    )
    if len(partitions) > 1:
        branches.append(Filter("or", children=partitions))
    else:
        branches.extend(partitions)
    # Rows created by the explicit stage API have no durable generation. They remain
    # visible only until the same source enters manifest-managed execution.
    visible = tuple(p for p in scope.data_source_ids if p not in inactive)
    if visible:
        unmanaged_parts = [
            Filter.one_of("data_source_id", visible),
            Filter.negate(Filter.exists("generation_id")),
        ]
        exclusions = []
        for partition in visible:
            if managed := managed_by_source.get(partition):
                owned = Filter.one_of("source_id", sorted(managed))
                if len(visible) > 1:
                    owned = Filter.all(Filter.eq("data_source_id", partition), owned)
                exclusions.append(owned)
        if exclusions:
            blocked = (
                exclusions[0]
                if len(exclusions) == 1
                else Filter("or", children=_PartitionGroups(exclusions))
            )
            unmanaged_parts.append(Filter.negate(blocked))
        branches.append(Filter.all(*unmanaged_parts))
    if not branches:
        # Every string is a potential real identifier, including a sentinel.
        return Filter.one_of("data_source_id", ())
    return branches[0] if len(branches) == 1 else Filter.any(*branches)


def has_search_scope_filters() -> bool:
    """Return whether the active request scope adds an actual storage filter."""

    scope = get_search_scope()
    return get_active_generation_scope() is not None or (
        scope is not None
        and bool(
            scope.data_source_ids
            or scope.source_ids
            or scope.source_types
            or scope.start_time is not None
            or scope.end_time is not None
        )
    )


def build_time_range_filter(
    start_time: datetime | None,
    end_time: datetime | None,
) -> Filter | None:
    """Build the event/chunk time-overlap predicate used by vector backends."""

    if not start_time and not end_time:
        return None
    point_bounds: dict[str, Any] = {}
    if start_time:
        point_bounds["gte"] = start_time
    if end_time:
        point_bounds["lte"] = end_time

    overlap = [Filter.exists("end_time")]
    if end_time:
        overlap.append(Filter.range("start_time", lte=end_time))
    if start_time:
        overlap.append(Filter.range("end_time", gte=start_time))
    point = Filter.all(
        Filter.negate(Filter.exists("end_time")),
        Filter.range("start_time", **point_bounds),
    )
    return Filter.any(Filter.all(*overlap), point)


def append_scope_filters(
    filters: list[Filter],
    *,
    data_source_ids: bool = True,
    source_ids: bool = True,
    source_types: bool = True,
    time_range: bool = True,
    active_generations: bool = True,
) -> None:
    """只追加目标索引实际声明的作用域字段。"""

    scope = get_search_scope()
    if scope is not None:
        if data_source_ids and scope.data_source_ids:
            filters.append(Filter.one_of("data_source_id", list(scope.data_source_ids)))
        if source_ids and scope.source_ids:
            filters.append(Filter.one_of("source_id", list(scope.source_ids)))
        if source_types and scope.source_types:
            filters.append(Filter.one_of("source_type", list(scope.source_types)))
        if time_range:
            if time_filter := build_time_range_filter(scope.start_time, scope.end_time):
                filters.append(time_filter)
    if active_generations and (visibility := get_active_generation_scope()) is not None:
        filters.append(active_generation_vector_filter(visibility))


class _ScopeID(String):
    """SQLite accepts embedded NULs in stored values but not in SQL text."""

    def literal_processor(self, dialect: Any) -> Any:
        quote = super().literal_processor(dialect)
        if dialect.name != "sqlite":
            return quote
        return lambda value: quote(value).replace("\x00", "' || char(0) || '")


def _snapshot_values(values: list[Any], dialect: str = "", *, paired: bool = False) -> Any:
    if dialect == "dm" and paired:
        # DM expands composite IN literals into a large expression tree even
        # when they are bound. Keep one immutable snapshot in a single CLOB.
        # Only fixed, positional column names are interpolated.
        names = [f"k{i}" for i in range(len(values[0]))]
        columns_sql = ", ".join(
            f"{name} VARCHAR(2048) PATH '$[{i}]'" for i, name in enumerate(names)
        )
        statement = text(
            f"SELECT {', '.join(names)} FROM JSON_TABLE(CAST(:snapshot AS CLOB), "
            f"'$[*]' COLUMNS ({columns_sql}))"
        ).bindparams(
            bindparam("snapshot", json.dumps(values, ensure_ascii=False), type_=Text(), unique=True)
        )
        return statement.columns(**{name: String() for name in names})
    if dialect == "postgresql":
        # PostgreSQL expands row IN lists as a deep OR tree. Parallel unnest
        # projects equal-length arrays as paired rows with constant SQL size.
        columns = zip(*values, strict=True) if paired else (values,)
        return select(
            *(func.unnest(bindparam(None, column, type_=ARRAY(String()))) for column in columns)
        )
    return bindparam(
        None,
        values,
        expanding=True,
        literal_execute=True,
        type_=TupleType(*(_ScopeID() for _ in values[0])) if paired else _ScopeID(),
    )


def source_id_predicate(column: Any, source_ids: Sequence[str]) -> Any:
    """Keep an indexed lookup but exclude case and padding aliases on MySQL."""
    # A time-scoped query matches both chunks and events. Leave room for
    # partition and generation predicates under SQLite's 999-variable limit.
    values = list(source_ids)
    candidates = _snapshot_values(values) if len(values) > 128 else values
    # Cast the column only. PyMySQL expects bytes for BINARY parameters, but
    # the supplied IDs remain textual values.
    exact = type_coerce(cast(column, _KEY), String())
    return and_(column.in_(candidates), exact.in_(candidates))


def active_generation_predicate(
    model: Any, *, scope: ActiveGenerationScope | None = None
) -> Any | None:
    """Return the SQL equivalent of the vector generation visibility predicate."""
    if scope is None:
        scope = get_active_generation_scope()
    if scope is None:
        return None
    # Match each record against a single captured set of composite keys.
    # Per-partition ORs of row INs hit OceanBase optimizer error 4016 when
    # a branch has a single input and are expensive for many partitions.
    partitions = tuple(p for p in scope.data_source_ids if p not in scope.inactive_data_source_ids)
    if not partitions:
        return false()
    # MySQL-compatible collations can fold case and trailing spaces. The
    # partition predicate keeps its index as well as checking exact bytes.
    owner = cast(model.data_source_id, _KEY)
    source = cast(model.source_id, _KEY)
    generation = cast(model.generation_id, _KEY)
    visible = model.generation_id.is_(None)
    if scope.managed_sources:
        keys = _snapshot_values(list(scope.managed_sources), scope.sql_dialect, paired=True)
        visible = and_(visible, ~tuple_(owner, source).in_(keys))
    if scope.generations:
        rows = [(row.data_source_id, row.source_id, row.generation_id) for row in scope.generations]
        versions = _snapshot_values(rows, scope.sql_dialect, paired=True)
        visible = or_(visible, tuple_(owner, source, generation).in_(versions))
    return and_(source_id_predicate(model.data_source_id, partitions), visible)


def apply_active_generation_scope(statement: Any, model: Any) -> Any:
    predicate = active_generation_predicate(model)
    return statement.where(predicate) if predicate is not None else statement


def source_event_scope_predicate(
    statement: Any, event_model: Any, scope: RepositorySearchScope
) -> Any:
    """Apply an explicit request scope to a SourceEvent candidate query."""

    statement = statement.where(event_model.not_deleted())
    statement = apply_active_generation_scope(statement, event_model)
    if scope.data_source_ids:
        statement = statement.where(
            source_id_predicate(event_model.data_source_id, scope.data_source_ids)
        )
    if scope.source_ids:
        statement = statement.where(source_id_predicate(event_model.source_id, scope.source_ids))
    if scope.source_types:
        statement = statement.where(event_model.source_type.in_(list(scope.source_types)))
    if scope.end_time is not None:
        statement = statement.where(event_model.start_time <= scope.end_time)
    if scope.start_time is not None:
        statement = statement.where(
            or_(
                event_model.end_time >= scope.start_time,
                and_(
                    event_model.end_time.is_(None),
                    event_model.start_time >= scope.start_time,
                ),
            )
        )
    return statement


def apply_source_event_scope(statement: Any, event_model: Any) -> Any:
    """Apply the active request scope before relational candidate limiting/ranking."""

    scope = get_search_scope()
    if scope is None:
        return statement
    return source_event_scope_predicate(statement, event_model, scope)


async def fetch_event_ids_for_entities(
    session: Any,
    entity_ids: Sequence[str],
    data_source_ids: Sequence[str] | None = None,
    *,
    distinct: bool = False,
) -> list[Any]:
    """Entity -> event recall channel shared by the search modules."""

    from sqlalchemy import select

    from aimlab.sag.db import EventEntity, SourceEvent

    stmt = (
        select(EventEntity.event_id)
        .join(SourceEvent, SourceEvent.id == EventEntity.event_id)
        .where(EventEntity.entity_id.in_(list(entity_ids)))
    )
    if distinct:
        stmt = stmt.distinct()
    if data_source_ids:
        stmt = stmt.where(SourceEvent.data_source_id.in_(list(data_source_ids)))
    stmt = apply_source_event_scope(stmt, SourceEvent)
    result = await session.execute(stmt)
    return [row[0] for row in result.fetchall()]
