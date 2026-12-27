"""Graph indexes are an optional optimization owned by explicit schema initialization."""

from __future__ import annotations

import pytest
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import create_async_engine

from aimlab.sag.db.base import Base
from aimlab.sag.db.query_indexes import _missing_query_indexes
from aimlab.sag.db.schema import mode_metadata, prepare_relation_schema
from aimlab.sag.db.version import CURRENT_SCHEMA_VERSION

_GRAPH = {
    "idx_universe_event_timeline",
    "idx_universe_event_category_timeline",
    "idx_universe_entity_event_timeline",
    "idx_universe_event_entity_weight",
}
_EFFECTIVE = {
    "idx_universe_event_effective_timeline",
    "idx_universe_event_category_effective_timeline",
}


@pytest.mark.filterwarnings("error::sqlalchemy.exc.SAWarning")
async def test_graph_indexes_only_created_by_explicit_init() -> None:
    engine = create_async_engine("sqlite+aiosqlite://")
    statements: list[str] = []

    @event.listens_for(engine.sync_engine, "before_cursor_execute")
    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    async def read_indexes():
        async with engine.connect() as connection:
            rows = await connection.exec_driver_sql(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type='index' AND name LIKE 'idx_universe_%'"
            )
            return dict(rows.all())

    try:
        await prepare_relation_schema(engine, provider="sqlite", storage_mode="lite")
        assert not await read_indexes()
        for _ in range(2):
            await prepare_relation_schema(
                engine, provider="sqlite", storage_mode="lite", explicit_init=True
            )
            indexes = await read_indexes()
            assert set(indexes) == _GRAPH | _EFFECTIVE
            assert all("COALESCE(start_time, created_time)" in indexes[name] for name in _EFFECTIVE)
        async with engine.begin() as connection:
            await connection.exec_driver_sql("DROP INDEX idx_universe_event_timeline")
            version = await connection.scalar(text("SELECT schema_version FROM sag_schema_meta"))
            assert version == CURRENT_SCHEMA_VERSION
        statements.clear()
        await prepare_relation_schema(engine, provider="sqlite", storage_mode="lite")
        assert not any(sql.startswith(("CREATE ", "DROP ", "ALTER ")) for sql in statements)
        for metadata in (Base.metadata, mode_metadata("lite"), mode_metadata("normal")):
            assert not {
                index.name for table in metadata.tables.values() for index in table.indexes
            } & (_GRAPH | _EFFECTIVE)
    finally:
        await engine.dispose()


@pytest.mark.parametrize("dialect", ["postgresql", "mysql"])
def test_graph_index_dialects(dialect: str) -> None:
    # Both MySQL and OceanBase use SQLAlchemy's mysql dialect.
    existing = "idx_universe_event_timeline"
    statements = dict(_missing_query_indexes(dialect, {"source_event": [{"name": existing}]}))
    expected = _GRAPH - {existing}
    if dialect == "postgresql":
        expected |= _EFFECTIVE
    assert set(statements) == expected
    assert all(("IF NOT EXISTS" in sql) == (dialect == "postgresql") for sql in statements.values())
