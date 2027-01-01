"""实例级 SQL 运行时。

关系 Store 与 SQL 向量 Store 各自持有一个 ``SqlRuntime``。即使两套配置指向
同一个 PostgreSQL/OceanBase，它们也会建立独立 engine、连接池和 session factory。
"""

from __future__ import annotations

import math
import ssl
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from sqlalchemy.dialects import registry
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from aimlab.sag.exceptions import ValidationError

if TYPE_CHECKING:
    from aimlab.sag.config import OceanBaseConnectionConfig, SQLTLSConfig


class SqlRuntime:
    """惰性创建并拥有一个 SQLAlchemy async engine/连接池。"""

    def __init__(self, config: Any, *, echo: bool = False) -> None:
        self.config = config
        self.provider = str(config.provider).lower()
        self._echo = echo
        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None
        self._wal_deferred = False

    def defer_sqlite_wal(self) -> None:
        """Defer the persistent file change until DataEngine accepts the schema."""
        if self._engine is None and self.provider == "sqlite":
            self._wal_deferred = bool(getattr(self.config, "sqlite_wal", False))

    async def enable_deferred_wal(self) -> None:
        if self._wal_deferred:
            async with self.engine().connect() as connection:
                await connection.exec_driver_sql("PRAGMA journal_mode=WAL")
            self._wal_deferred = False

    @property
    def database_url(self) -> str:
        provider = self.provider
        if provider == "sqlite":
            return f"sqlite+aiosqlite:///{self.config.path}"

        if provider in ("dm", "opengauss"):
            return URL.create(
                "dm+aim_async" if provider == "dm" else "opengauss+async_gaussdb",
                username=self.config.user,
                password=self.config.password,
                host=self.config.host,
                port=self.config.port,
                database=self.config.database,
            ).render_as_string(hide_password=False)

        # SQLAlchemy treats '+' literally in URL credentials, unlike query strings.
        user = quote(self.config.user, safe="")
        password = quote(self.config.password, safe="")
        host = self.config.host
        port = self.config.port
        database = self.config.database
        if provider in ("postgres", "postgresql"):
            return f"postgresql+asyncpg://{user}:{password}@{host}:{port}/{database}"
        return f"mysql+aiomysql://{user}:{password}@{host}:{port}/{database}?charset=utf8mb4"

    def engine(self) -> AsyncEngine:
        if self._engine is not None:
            return self._engine

        if self.provider == "sqlite":
            from sqlalchemy import event

            busy_timeout_ms = int(getattr(self.config, "sqlite_busy_timeout_ms", 5000))
            wal = getattr(self.config, "sqlite_wal", False)
            self._engine = create_async_engine(
                self.database_url,
                echo=self._echo,
                pool_pre_ping=True,
            )

            @event.listens_for(self._engine.sync_engine, "connect")
            def _configure_sqlite(dbapi_conn: Any, _record: Any) -> None:
                cursor = dbapi_conn.cursor()
                try:
                    cursor.execute("PRAGMA foreign_keys=ON")
                    cursor.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
                    if wal and not self._wal_deferred:
                        cursor.execute("PRAGMA journal_mode=WAL")
                finally:
                    cursor.close()
        else:
            options: dict[str, Any] = {}
            tls = getattr(self.config, "tls", None)
            connect_args: dict[str, Any]
            if self.provider == "opengauss":
                registry.register(
                    "opengauss.async_gaussdb",
                    "aimlab.sag.core.storage.opengauss",
                    "OpenGaussDialect",
                )
            if self.provider == "dm":
                if tls is not None:
                    raise ValidationError("DM uses the native DM driver SSL settings")
                import dmPython

                registry.register(
                    "dm.aim_async",
                    "aimlab.sag.core.storage.dameng",
                    "DamengDialect",
                )

                connect_args = {
                    "local_code": dmPython.PG_UTF8,
                    "autoCommit": False,
                    # dmPython expects milliseconds. A positive fractional timeout
                    # must not truncate to zero.
                    "login_timeout": math.ceil(self.config.connect_timeout * 1000),
                }
            elif self.provider in ("postgres", "postgresql", "opengauss"):
                connect_args = {
                    "server_settings": {"timezone": "UTC"},
                    "timeout": float(getattr(self.config, "connect_timeout", 10.0)),
                    "command_timeout": float(getattr(self.config, "command_timeout", 30.0)),
                }
                if tls is not None:
                    connect_args["ssl"] = sql_ssl_context(tls)
            elif tls is not None:
                from .mysql_tls import tls_creator

                # SQLAlchemy does not apply URL parameters to a custom async creator.
                options["async_creator"] = tls_creator(self.config, sql_ssl_context(tls))
                connect_args = {}
            else:
                connect_args = {
                    "init_command": "SET time_zone='+00:00'",
                    "connect_timeout": float(getattr(self.config, "connect_timeout", 10.0)),
                }
            self._engine = create_async_engine(
                self.database_url,
                echo=self._echo,
                pool_size=self.config.pool_size,
                max_overflow=self.config.max_overflow,
                pool_pre_ping=True,
                pool_recycle=self.config.pool_recycle,
                pool_timeout=float(getattr(self.config, "pool_timeout", 30.0)),
                connect_args=connect_args,
                **options,
            )
        return self._engine

    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        if self._session_factory is None:
            self._session_factory = async_sessionmaker(
                self.engine(),
                class_=AsyncSession,
                expire_on_commit=False,
                autoflush=False,
                autocommit=False,
            )
        return self._session_factory

    def session(self) -> AsyncSession:
        """Create one relation/vector-side session from this runtime's own pool."""
        return self.session_factory()()

    async def close(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()
        self._engine = None
        self._session_factory = None
        self._wal_deferred = False


def sql_ssl_context(config: SQLTLSConfig) -> ssl.SSLContext:
    """Use the same certificate verification policy for each SQL transport."""

    if config.mode == "require":
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    else:
        context = ssl.create_default_context(cafile=config.ca_file)
        context.check_hostname = config.mode == "verify-full"
    if config.client_cert_file is not None:
        context.load_cert_chain(
            certfile=config.client_cert_file,
            keyfile=config.client_key_file,
        )
    return context


def mysql_connect(config: OceanBaseConnectionConfig) -> Any:
    """Open a synchronous MySQL-protocol connection for the OceanBase image index."""
    from pymysql import Connection

    connection = Connection
    options: dict[str, Any] = {}
    if config.tls is not None:
        from .mysql_tls import TLSConnection

        connection = TLSConnection
        options["ssl"] = sql_ssl_context(config.tls)
    return connection(
        host=config.host,
        port=config.port,
        user=config.user,
        password=config.password,
        database=config.database,
        charset="utf8mb4",
        # The initial server status can disagree with @@autocommit on OB.
        # Set it explicitly before image publication can issue any DML.
        init_command="SET SESSION autocommit=0",
        autocommit=False,
        **options,
    )
