"""Use the openGauss asyncio client without changing the PostgreSQL dialect."""

from __future__ import annotations

from typing import Any

from sqlalchemy.dialects.postgresql.asyncpg import AsyncAdapt_asyncpg_dbapi, PGDialect_asyncpg
from sqlalchemy.engine import Connection

from aimlab.sag.exceptions import StorageInitializationError


class OpenGaussDialect(PGDialect_asyncpg):
    """openGauss uses the PostgreSQL 9.2 catalog and a different login protocol."""

    driver = "async_gaussdb"
    supports_statement_cache = True

    @classmethod
    def import_dbapi(cls) -> Any:
        import async_gaussdb

        return AsyncAdapt_asyncpg_dbapi(async_gaussdb)

    def _get_server_version_info(self, connection: Connection) -> tuple[int, ...]:
        version = connection.exec_driver_sql("SELECT version()").scalar_one()
        if "opengauss" not in version.lower():
            raise StorageInitializationError("Expected an openGauss server")
        mode = connection.exec_driver_sql("SHOW sql_compatibility").scalar_one()
        if mode.upper() != "PG":
            raise StorageInitializationError("openGauss requires DBCOMPATIBILITY = 'PG'")
        # The server banner reports the product release, not its PG catalog version.
        return (9, 2, 4)
