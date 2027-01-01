"""Connection settings apply to each physical connection without global driver changes."""

from __future__ import annotations

import ssl
import sys
from contextlib import AsyncExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiomysql
import pymysql
import pytest
from pymysql.constants import CLIENT
from sqlalchemy import text
from sqlalchemy.engine import make_url

from aimlab.sag.config import OceanBaseConnectionConfig, RelationalConfig, SQLTLSConfig
from aimlab.sag.core.storage import mysql_tls, runtime
from aimlab.sag.exceptions import ValidationError


@pytest.mark.parametrize("provider", ["mysql", "oceanbase", "postgres", "dm", "opengauss"])
def test_server_url_preserves_spaces_and_literal_plus_signs(provider):
    config = RelationalConfig(provider=provider, user="team + user", password="a + b@:/%?#")
    url = make_url(runtime.SqlRuntime(config).database_url)
    assert (url.username, url.password) == (config.user, config.password)


@pytest.mark.parametrize(
    ("version", "mode", "ok"),
    [("openGauss 7", "PG", True), ("PostgreSQL 16", "PG", False), ("openGauss 7", "A", False)],
)
def test_opengauss_requires_a_pg_compatible_database(version, mode, ok):
    from aimlab.sag.core.storage.opengauss import OpenGaussDialect
    from aimlab.sag.exceptions import StorageInitializationError

    connection = Mock()
    connection.exec_driver_sql.return_value.scalar_one.side_effect = [version, mode]
    dialect = OpenGaussDialect()
    if ok:
        assert dialect._get_server_version_info(connection) == (9, 2, 4)
    else:
        with pytest.raises(StorageInitializationError):
            dialect._get_server_version_info(connection)


async def test_sqlite_configures_every_pool_connection(tmp_path):
    config = RelationalConfig(
        provider="sqlite",
        path=str(tmp_path / "store.db"),
        sqlite_busy_timeout_ms=30_000,
        sqlite_wal=True,
    )
    sql = runtime.SqlRuntime(config)
    try:
        async with AsyncExitStack() as stack:
            for _ in range(4):
                connection = await stack.enter_async_context(sql.engine().connect())
                assert await connection.scalar(text("PRAGMA busy_timeout")) == 30_000
                assert await connection.scalar(text("PRAGMA journal_mode")) == "wal"
                assert await connection.scalar(text("PRAGMA foreign_keys")) == 1
    finally:
        await sql.close()
    with pytest.raises(ValidationError):
        RelationalConfig(provider="sqlite", sqlite_busy_timeout_ms=-1)


@pytest.mark.parametrize(
    ("mode", "verify", "check_host"),
    [
        ("require", ssl.CERT_NONE, False),
        ("verify-ca", ssl.CERT_REQUIRED, False),
        ("verify-full", ssl.CERT_REQUIRED, True),
    ],
)
def test_tls_verification_modes(mode, verify, check_host):
    context = runtime.sql_ssl_context(SQLTLSConfig(mode=mode))
    assert context.verify_mode == verify
    assert context.check_hostname is check_host


async def test_tls_rejects_unsupported_servers_before_authentication(monkeypatch):
    sync = Mock()
    async_auth = AsyncMock()
    monkeypatch.setattr(pymysql.Connection, "_request_authentication", sync)
    monkeypatch.setattr(aiomysql.Connection, "_request_authentication", async_auth)
    greeting = SimpleNamespace(server_capabilities=0)
    with pytest.raises(pymysql.OperationalError, match="TLS is required"):
        mysql_tls.TLSConnection._request_authentication(greeting)
    with pytest.raises(pymysql.OperationalError, match="TLS is required"):
        await mysql_tls._AsyncTLSConnection._request_authentication(greeting)
    sync.assert_not_called()
    async_auth.assert_not_called()


async def test_oceanbase_vector_pool_upgrades_existing_stream_before_auth(monkeypatch):
    config = OceanBaseConnectionConfig(
        host="ob", user="user", password="key", database="vectors", tls=SQLTLSConfig()
    )
    writer = SimpleNamespace(start_tls=AsyncMock())
    engine = Mock()
    monkeypatch.setattr(runtime, "create_async_engine", engine)

    async def handshake(conn):
        conn._writer = writer
        conn.server_capabilities = CLIENT.SSL
        conn.write_packet = Mock()
        await conn._request_authentication()

    async def authenticate(conn):
        writer.start_tls.assert_awaited_once()
        assert writer.start_tls.await_args.kwargs["server_hostname"] == "ob"
        assert conn._secure

    monkeypatch.setattr(aiomysql.Connection, "_connect", handshake)
    monkeypatch.setattr(aiomysql.Connection, "_request_authentication", authenticate)
    runtime.SqlRuntime(config).engine()
    conn = await engine.call_args.kwargs["async_creator"]()
    conn._writer = None
    assert conn._ssl_context.check_hostname
    assert conn.db == "vectors"
    assert conn.port == 2881


@pytest.mark.parametrize(
    ("seconds", "milliseconds"),
    [(10.0, 10_000), (1.25, 1_250), (0.0001, 1)],
)
def test_dm_login_timeout_uses_milliseconds(monkeypatch, seconds, milliseconds):
    monkeypatch.setitem(sys.modules, "dmPython", SimpleNamespace(PG_UTF8=1))
    engine = Mock()
    monkeypatch.setattr(runtime, "create_async_engine", engine)
    runtime.SqlRuntime(RelationalConfig(provider="dm", connect_timeout=seconds)).engine()
    assert engine.call_args.kwargs["connect_args"]["login_timeout"] == milliseconds


def test_dm_transport_validation_also_covers_unvalidated_copies():
    config = RelationalConfig(provider="dm").model_copy(update={"tls": SQLTLSConfig()})
    with pytest.raises(ValidationError, match="native DM"):
        runtime.SqlRuntime(config).engine()


def test_dm_schema_check_closes_wrong_connection(monkeypatch):
    pytest.importorskip("dmSQLAlchemy.dmasync")
    from dmSQLAlchemy.dmasync import DMDialectAsync_dmasync

    from aimlab.sag.core.storage.dameng import DamengDialect
    from aimlab.sag.exceptions import StorageInitializationError

    dialect = DamengDialect()
    driver = Mock()
    cursor = Mock()
    driver.cursor.return_value = nullcontext(cursor)
    cursor.fetchone.return_value = ("OTHER",)
    monkeypatch.setattr(DMDialectAsync_dmasync, "connect", Mock(return_value=driver))
    execute = Mock()
    monkeypatch.setattr(dialect, "dm_do_execute", execute)
    with pytest.raises(StorageInitializationError, match="wrong schema"):
        dialect.connect(database="APP")
    driver.close.assert_called_once_with()
    assert execute.call_count == 1
    assert "CURRENT_SCHEMA" in execute.call_args.args[1]


async def test_dm_closes_native_connection_if_driver_initialization_fails(monkeypatch):
    pytest.importorskip("dmSQLAlchemy.dmasync")
    from dmSQLAlchemy.dmasync import DMDialectAsync_dmasync
    from sqlalchemy.util.concurrency import await_only, greenlet_spawn

    from aimlab.sag.core.storage.dameng import DamengDialect

    native = SimpleNamespace(close=AsyncMock())
    creator = AsyncMock(return_value=native)

    def reject(self, *, async_creator_fn, **kwargs):
        # DM can open a session but fail to create the first cursor.
        await_only(async_creator_fn(**kwargs))
        raise RuntimeError("cursor initialization failed")

    monkeypatch.setattr(DMDialectAsync_dmasync, "connect", reject)
    with pytest.raises(RuntimeError, match="cursor initialization failed"):
        await greenlet_spawn(DamengDialect().connect, database="APP", async_creator_fn=creator)
    creator.assert_awaited_once_with(database="APP")
    native.close.assert_awaited_once_with()


def test_dm_table_checks_use_the_scoped_connection_and_include_views():
    pytest.importorskip("dmSQLAlchemy.dmasync")
    from aimlab.sag.core.storage.dameng import DamengDialect

    dialect = DamengDialect()
    dialect.default_schema_name = "app"
    connection = Mock(spec=["exec_driver_sql"])
    connection.exec_driver_sql.return_value.first.side_effect = [(1,), None]
    assert dialect.has_table(connection, "documents")
    sql, params = connection.exec_driver_sql.call_args.args
    assert "all_tables" in sql and "all_views" in sql
    assert params == ("APP", "DOCUMENTS", "APP", "DOCUMENTS")
    assert not dialect.has_table(connection, "MixedCase", schema="another")
    params = connection.exec_driver_sql.call_args.args[1]
    assert params == ("ANOTHER", "MixedCase", "ANOTHER", "MixedCase")


def test_dm_orders_composite_indexes_and_caches_only_within_one_schema_inspection():
    pytest.importorskip("dmSQLAlchemy.dmasync")
    from aimlab.sag.core.storage.dameng import DamengDialect

    dialect = DamengDialect()
    dialect.default_schema_name = "app"
    connection = Mock(spec=["exec_driver_sql"])
    connection.exec_driver_sql.side_effect = [
        [
            ("ARTICLE", "IDX_NAME", "NONUNIQUE", "NAME"),
            ("ARTICLE", "IDX_OWNER", "UNIQUE", "USER_ID"),
            ("ARTICLE", "IDX_OWNER", "UNIQUE", "ARTICLE_ID"),
            ("Other", "IDX_TYPE", "NONUNIQUE", "KIND"),
        ],
        [],
        [],
    ]
    cache: dict = {}
    article = dialect.get_indexes(connection, "article", info_cache=cache)
    assert article == [
        {"name": "idx_name", "unique": False, "column_names": ["name"]},
        {"name": "idx_owner", "unique": True, "column_names": ["user_id", "article_id"]},
    ]
    assert dialect.get_indexes(connection, "Other", info_cache=cache) == [
        {"name": "idx_type", "unique": False, "column_names": ["kind"]}
    ]
    assert dialect.get_indexes(connection, "empty", info_cache=cache) == []
    sql, params = connection.exec_driver_sql.call_args.args
    assert "ORDER BY i.table_name, i.index_name, c.column_position" in sql
    assert params == ("APP",)
    connection.exec_driver_sql.assert_called_once()
    assert dialect.get_indexes(connection, "article", schema="other", info_cache=cache) == []
    assert connection.exec_driver_sql.call_args.args[1] == ("OTHER",)
    assert dialect.get_indexes(connection, "article", info_cache={}) == []
    assert connection.exec_driver_sql.call_count == 3


def test_dm_constraint_rows_stay_ordered_and_scoped_to_one_inspector():
    pytest.importorskip("dmSQLAlchemy.dmasync")
    from aimlab.sag.core.storage.dameng import DamengDialect

    dialect = DamengDialect()
    dialect.default_schema_name = "app"
    first = ("FK_ED", "R", "SOURCE", "DOC", "SOURCE_ID", "APP", 1, 1, "CASCADE")
    second = ("FK_ED", "R", "DOC_ID", "DOC", "ID", "APP", 2, 2, "CASCADE")
    pk = ("PK_DOC", "P", "ID", None, None, None, 1, None, None)
    connection = Mock(spec=["exec_driver_sql"])
    connection.exec_driver_sql.side_effect = [
        [("DOC", *pk), ("EVENT", *first), ("EVENT", *second)],
        [],
    ]
    cache: dict = {}
    assert dialect._get_constraint_data(connection, "DOC", info_cache=cache) == [pk]
    assert dialect._get_constraint_data(connection, "EVENT", info_cache=cache) == [first, second]
    sql, params = connection.exec_driver_sql.call_args.args
    assert "r.position = c.position" in sql
    assert params == ("APP",)
    connection.exec_driver_sql.assert_called_once()
    assert dialect._get_constraint_data(connection, "DOC", info_cache={}) == []
