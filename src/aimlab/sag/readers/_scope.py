"""Shared SQL scope for published content, graph and timeline reads."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import String, and_, cast, false, func, literal, or_, select, tuple_, type_coerce
from sqlalchemy.dialects.mysql import BINARY
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import BindParameter, ColumnElement

from aimlab.sag.db.models import (
    Article,
    SAGDataSourceManifest,
    SAGSourceManifest,
    SourceEvent,
)
from aimlab.sag.exceptions import InvalidInputError

# Preserve the ordinary index lookup and verify candidate identifiers under
# byte equality. MySQL-compatible collations may fold case and trailing blanks.
# Casting a PostgreSQL CHAR column to VARCHAR removes fixed-width padding.
_KEY = String().with_variant(BINARY(), "mysql", "mariadb")


def _key(value: Any) -> Any:
    if isinstance(value, str):
        value = literal(value, type_=String())
    return type_coerce(cast(value, _KEY), String())


def same_id(column: Any, value: Any) -> Any:
    if value is None:
        return column.is_(None)
    return and_(column == value, _key(column) == _key(value))


def any_id(column: Any, values: Collection[str] | BindParameter[Any]) -> Any:
    return and_(column.in_(values), _key(column).in_(values))


def check_limit(limit: int) -> None:
    # SQLite interprets a negative LIMIT as an unbounded query.
    if not isinstance(limit, int) or limit < 0:
        raise InvalidInputError("Read limit must be a nonnegative integer")


def _register_casefold(connection: Connection) -> None:
    # Readers can be bound to an existing host session, outside SAG's engine
    # factory. Install once per physical SQLite connection, including pooled ones.
    if not connection.info.get("aimlab_casefold"):
        dbapi: Any = connection.connection.dbapi_connection
        dbapi.create_function(
            "aimlab_casefold",
            1,
            lambda value: value.casefold() if value is not None else None,
            deterministic=True,
        )
        connection.info["aimlab_casefold"] = True


async def literal_match(
    session: AsyncSession, column: Any, pattern: str, *, exact: bool = False
) -> Any:
    """Case-insensitive literal matching before ordering and limiting results."""
    if session.get_bind().dialect.name == "sqlite":
        connection = await session.connection()
        await connection.run_sync(_register_casefold)
        folded = func.aimlab_casefold(column)
        needle = pattern.casefold()
        return folded == needle if exact else func.instr(folded, needle) > 0
    needle = pattern.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return column.ilike(needle if exact else f"%{needle}%", escape="\\")


def visible_generation(
    model: Any,
    *,
    data_source_id: str | None = None,
) -> Any:
    """Match published rows, including unversioned carriers from early releases."""
    if model is Article:
        # The article carrier can be staged before its new chunks become visible.
        source_id = Article.id
        generation_id = Article.extra_data["sag_pipeline"]["generation_id"].as_string()
    else:
        source_id = model.source_id
        generation_id = model.generation_id
    namespace = model.data_source_id if data_source_id is None else data_source_id
    manifests = select(_key(SAGSourceManifest.source_id)).where(
        same_id(SAGSourceManifest.data_source_id, namespace)
    )
    ready = manifests.where(same_id(SAGSourceManifest.status, "ready"))
    managed: ColumnElement[bool]
    active: ColumnElement[bool]
    unversioned = generation_id.is_(None)
    if data_source_id is None or model is Article:
        # Point reads and cross-source joins look up just the matching manifest by primary key.
        same_input = same_id(SAGSourceManifest.source_id, source_id)
        managed = manifests.where(same_input).correlate(model).exists()
        current = same_id(SAGSourceManifest.active_generation_id, generation_id)
        if model is Article:
            # PublishedPartition accepts early articles without a generation
            # marker. Only a ready manifest with a publication may expose one.
            unversioned = or_(unversioned, same_id(generation_id, ""))
            current = and_(
                SAGSourceManifest.active_generation_id.is_not(None), or_(unversioned, current)
            )
        active = ready.where(same_input, current).correlate(model).exists()
    else:
        # For aggregates, let SQLite build the set of visible pairs once per query.
        managed = _key(source_id).in_(manifests)
        active = tuple_(_key(source_id), _key(generation_id)).in_(
            ready.add_columns(_key(SAGSourceManifest.active_generation_id))
        )
    inactive_source = (
        select(SAGDataSourceManifest.data_source_id)
        .where(
            same_id(SAGDataSourceManifest.data_source_id, namespace),
            SAGDataSourceManifest.active.is_(False),
        )
        .correlate(model)
        .exists()
    )
    visible = and_(~inactive_source, or_(active, and_(unversioned, ~managed)))
    return (
        visible
        if data_source_id is None
        else and_(same_id(model.data_source_id, data_source_id), visible)
    )


class PublishedQueries:
    """Read from an existing host-owned session. Construct a fresh reader for each scope.

    The keys are data source IDs. Values limit each partition to specific input IDs.
    None includes every published input of that partition. Empty scopes match nothing.
    """

    def __init__(self, session: AsyncSession, sources: Mapping[str, Sequence[str] | None]) -> None:
        self._session = session
        self._sources: dict[str, tuple[str, ...] | None] = {}
        for partition, ids in sources.items():
            if not isinstance(partition, str) or not partition.strip():
                raise InvalidInputError("A read scope requires a non-empty data source ID")
            if ids is not None:
                if isinstance(ids, str) or any(
                    not isinstance(i, str) or not i.strip() for i in ids
                ):
                    raise InvalidInputError("Input IDs must be a collection of non-empty strings")
                if not ids:
                    continue
            self._sources[partition] = tuple(ids) if ids is not None else None

    def _time_key(self, value: Any) -> Any:
        # SQLite CURRENT_TIMESTAMP omits the ORM's zero fraction. Strip only
        # that spelling so real microseconds remain part of the sort key.
        if self._session.get_bind().dialect.name == "sqlite":
            return func.replace(value, ".000000", "")
        return value

    def _where(self, model: Any, *, point: bool = False) -> Any:
        if not self._sources:
            return false()
        source_id = Article.id if model is Article else model.source_id
        # MySQL's dependent tuple-IN subquery can scan a whole partition for
        # each event. Its correlated EXISTS uses both manifest primary keys.
        if (
            not point
            and len(self._sources) == 1
            and self._session.get_bind().dialect.name in {"sqlite", "postgresql"}
        ):
            partition, ids = next(iter(self._sources.items()))
            visible = visible_generation(model, data_source_id=partition)
            return visible if ids is None else and_(visible, any_id(source_id, ids))

        allowed = []
        for partition, ids in self._sources.items():
            condition = same_id(model.data_source_id, partition)
            if ids is not None:
                condition = and_(condition, any_id(source_id, ids))
            allowed.append(condition)
        return and_(or_(*allowed), visible_generation(model))

    def _events(self, as_of: datetime | None = None, *, point: bool = False) -> Any:
        visible = and_(self._where(SourceEvent, point=point), SourceEvent.not_deleted())
        if as_of is None:
            return visible
        return and_(
            visible,
            SourceEvent.created_time <= as_of,
            func.coalesce(SourceEvent.start_time, SourceEvent.created_time) <= as_of,
        )
