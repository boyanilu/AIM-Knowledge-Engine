"""DM8 SQLAlchemy compatibility for the regular, non-DBA application account."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from itertools import groupby
from typing import Any

from dmSQLAlchemy.dmasync import (
    AsyncAdapt_dmasync_cursor,
    DMDialectAsync_dmasync,
    DMExecutionContextAsync_dmasync,
    connect_async,
)
from dmSQLAlchemy.dmpython import DMCompiler_dmPython
from dmSQLAlchemy.json import JSONIndexType
from dmSQLAlchemy.types import _DMBoolean
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    Integer,
    LargeBinary,
    Numeric,
    String,
    Text,
    case,
    type_coerce,
)
from sqlalchemy.engine import Connection, reflection
from sqlalchemy.exc import NoSuchTableError
from sqlalchemy.sql.elements import False_, Label, True_
from sqlalchemy.sql.selectable import Exists
from sqlalchemy.types import NullType, TypeEngine
from sqlalchemy.util.concurrency import await_only

from aimlab.sag.exceptions import StorageInitializationError


class _Cursor(AsyncAdapt_dmasync_cursor):
    def fetchmany(self, size: int | None = None) -> Any:
        # dmSQLAlchemy reads fetchone/fetchall from the native cursor but
        # inherits fetchmany from an adapter whose local deque stays empty.
        cursor = self._cursor.raw
        return cursor.fetchmany() if size is None else cursor.fetchmany(size)


class _ExecutionContext(DMExecutionContextAsync_dmasync):
    def create_cursor(self) -> _Cursor:
        cursor = _Cursor(self._dbapi_connection.dbapi_connection)
        if self.dialect.arraysize:
            cursor.arraysize = self.dialect.arraysize
        return cursor


class _Boolean(_DMBoolean):
    def column_expression(self, column: Any) -> Any:
        # A DM predicate can filter rows but cannot be projected as a scalar.
        expr = column.element if isinstance(column, Label) else column
        if expr._is_implicitly_boolean or isinstance(expr, Exists):
            return type_coerce(case((expr, 1), (~expr, 0)), Boolean())
        return column


class _Numeric(Numeric[Decimal]):
    def result_processor(self, dialect: Any, coltype: Any) -> Any:
        if not self.asdecimal or self.scale is None:
            return super().result_processor(dialect, coltype)
        # The driver strips trailing zeroes. Restore the declared fixed scale
        # for snapshots and serialization without passing through a float.
        unit = Decimal(1).scaleb(-self.scale)
        return lambda value: None if value is None else Decimal(value).quantize(unit)


class _BigInteger(BigInteger):
    def bind_processor(self, dialect: Any) -> Any:
        # dmPython's batch binding infers a 32-bit C long from a small first
        # row on Windows. Decimal keeps even a later 64-bit integer exact.
        return lambda value: None if value is None else Decimal(value)


class _JsonIndex(JSONIndexType):
    def _format_value(self, value: Any) -> str:
        return f"$[{value}]" if isinstance(value, int) else str(super()._format_value(value))


class _Compiler(DMCompiler_dmPython):
    def _boolean_test(self, binary: Any, *, negate: bool, **kw: Any) -> str:
        # DM uses SMALLINT for boolean columns and does not allow comparisons
        # like (status IN (...)) = 0. Keep SQL NULL distinct from false.
        if binary.left._is_implicitly_boolean:
            test = self.process(binary.left, **kw)
            if isinstance(binary.right, False_):
                test = f"NOT ({test})"
        else:
            test = self._generate_generic_binary(binary, " = ", **kw)
            if not negate:
                return str(test)
        return f"CASE WHEN {test} THEN 1 ELSE 0 END = {0 if negate else 1}"

    def visit_is__binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        if isinstance(binary.right, (True_, False_)):
            return self._boolean_test(binary, negate=False, **kw)
        return str(self._generate_generic_binary(binary, " IS ", **kw))

    def visit_is_not_binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        if isinstance(binary.right, (True_, False_)):
            return self._boolean_test(binary, negate=True, **kw)
        return str(self._generate_generic_binary(binary, " IS NOT ", **kw))

    def visit_is_not_distinct_from_binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        # DECODE treats two NULLs as equal, including missing JSON keys.
        return f"DECODE({self.process(binary.left, **kw)}, {self.process(binary.right, **kw)}, 1, 0) = 1"

    def visit_is_distinct_from_binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        return f"DECODE({self.process(binary.left, **kw)}, {self.process(binary.right, **kw)}, 1, 0) = 0"

    def visit_aggregate_strings_func(self, fn: Any, **kw: Any) -> str:
        # LISTAGG2 returns a CLOB even for a long list of file names.
        return f"LISTAGG2{self.function_argspec(fn, **kw)}"

    def visit_eq_binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        if isinstance(binary.left.type, JSON) and isinstance(binary.right.type, JSON):
            return (
                f"JSON_EQUAL({self.process(binary.left, **kw)}, {self.process(binary.right, **kw)})"
            )
        return str(self._generate_generic_binary(binary, " = ", **kw))

    def _render_json_extract_from_binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        # Keep arrays and objects available for the next component of a path.
        if isinstance(binary.type, JSON):
            return (
                f"JSON_QUERY({self.process(binary.left, **kw)}, {self.process(binary.right, **kw)})"
            )
        value = super()._render_json_extract_from_binary(binary, operator, **kw)
        if isinstance(binary.type, Boolean):
            return f"CASE {value} WHEN 'true' THEN 1 WHEN 'false' THEN 0 END"
        return f"CAST({value} AS BIGINT)" if isinstance(binary.type, Integer) else str(value)


def _column_type(name: str, length: Any, precision: Any, scale: Any) -> TypeEngine[Any]:
    if name in {"VARCHAR", "VARCHAR2", "CHAR"}:
        return String(int(length))
    if name in {"NUMBER", "DECIMAL", "NUMERIC"}:
        return Numeric(int(precision), int(scale))
    return {
        "JSONB": JSON,
        "JSON": JSON,
        "INTEGER": Integer,
        "BIGINT": BigInteger,
        "SMALLINT": Boolean,
        "DATETIME": DateTime,
        "TIMESTAMP": DateTime,
        "FLOAT": Float,
        "TEXT": Text,
        "CLOB": Text,
        "BLOB": LargeBinary,
    }.get(name, NullType)()


class DamengDialect(DMDialectAsync_dmasync):
    # Use SQLAlchemy's JSON codec for lists, scalars and None as well as maps.
    # DM8 rejects escaped UTF-16 surrogate pairs, but accepts the UTF-8 text.
    colspecs = {
        **DMDialectAsync_dmasync.colspecs,
        BigInteger: _BigInteger,
        Boolean: _Boolean,
        Numeric: _Numeric,
        JSON: JSON,
        JSON.JSONIndexType: _JsonIndex,
    }
    _json_deserializer = staticmethod(json.loads)

    @staticmethod
    def _json_serializer(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    # DM cannot allocate fixed-width CHAR out parameters for the ORM's
    # synchronization RETURNING clause. Let SQLAlchemy preselect those keys.
    delete_returning = False
    update_returning = False
    supports_native_decimal = True
    execution_ctx_cls = _ExecutionContext
    statement_compiler = _Compiler
    supports_statement_cache = True

    @classmethod
    def get_async_dialect_cls(cls, url: Any) -> type[DamengDialect]:
        return cls

    def connect(self, *args: Any, **kwargs: Any) -> Any:
        schema = kwargs.get("database")
        if not schema:
            raise StorageInitializationError("DM requires the application schema name")
        # DM can log in and then reject the schema on its first cursor,
        # before SQLAlchemy has received a connection it can close. Track
        # the native session per attempt, never on the shared dialect.
        creator = kwargs.pop("async_creator_fn", connect_async)
        native: Any = None

        async def open_session(*a: Any, **kw: Any) -> Any:
            nonlocal native
            native = await creator(*a, **kw)
            return native

        try:
            dbapi = super().connect(*args, async_creator_fn=open_session, **kwargs)
        except BaseException:
            if native is not None:
                await_only(native.close())
            raise
        try:
            with dbapi.cursor() as cursor:
                # Verify the resolved schema before issuing application DDL or DML.
                self.dm_do_execute(
                    cursor, "SELECT SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') FROM DUAL", ()
                )
                if cursor.fetchone()[0] != schema.upper():
                    raise StorageInitializationError("DM session is in the wrong schema")
                self.dm_do_execute(cursor, "ALTER SESSION SET TIME_ZONE = '+00:00'", ())
        except BaseException:
            dbapi.close()
            raise
        return dbapi

    def do_ping(self, dbapi_connection: Any) -> bool:
        # The default ping calls cursor.execute without awaiting the DM coroutine.
        with dbapi_connection.cursor() as cursor:
            self.dm_do_execute(cursor, "SELECT 1 FROM DUAL", ())
            return bool(cursor.fetchone())

    @reflection.cache
    def has_table(
        self, connection: Connection, table_name: str, schema: str | None = None, **kw: Any
    ) -> bool:
        # dmSQLAlchemy reaches through the deprecated DBAPI connection proxy
        # for each check. Use the same user-visible tables and views via SQLAlchemy.
        owner = self.denormalize_name(schema or self.default_schema_name)
        name = self.denormalize_name(table_name)
        result = connection.exec_driver_sql(
            "SELECT 1 FROM all_tables WHERE owner = ? AND table_name = ? "
            "UNION ALL SELECT 1 FROM all_views WHERE owner = ? AND view_name = ?",
            (owner, name, owner, name),
        )
        return result.first() is not None

    def get_columns(
        self, connection: Connection, table_name: str, schema: str | None = None, **kw: Any
    ) -> list[dict[str, Any]]:
        # The upstream inspector joins the DBA-only SYS.SYSCOLUMNS even for
        # tables owned by this user. DM8 exposes our types in ALL_TAB_COLUMNS.
        rows = connection.exec_driver_sql(
            "SELECT column_name, data_type, char_length, data_precision, data_scale, "
            "nullable, data_default FROM all_tab_columns "
            "WHERE owner = ? AND table_name = ? ORDER BY column_id",
            (
                self.denormalize_name(schema or self.default_schema_name),
                self.denormalize_name(table_name),
            ),
        )
        columns = [
            {
                "name": self.normalize_name(name),
                "type": _column_type(kind, length, precision, scale),
                "nullable": nullable == "Y",
                "default": default,
            }
            for name, kind, length, precision, scale, nullable, default in rows
        ]
        if not columns:
            raise NoSuchTableError(table_name)
        return columns

    @reflection.cache
    def _schema_indexes(
        self, connection: Connection, owner: str, **kw: Any
    ) -> dict[str, list[dict[str, Any]]]:
        # DM8 scans the catalog even for a single table. Fetch the schema
        # once per Inspector, with no cache across validation passes.
        rows = connection.exec_driver_sql(
            "SELECT i.table_name, i.index_name, i.uniqueness, c.column_name "
            "FROM all_indexes i JOIN all_ind_columns c ON "
            "i.owner = c.index_owner AND i.index_name = c.index_name "
            "WHERE i.table_owner = ? "
            "ORDER BY i.table_name, i.index_name, c.column_position",
            (owner,),
        )
        indexes: dict[str, list[dict[str, Any]]] = {}
        for (table, name, kind), columns in groupby(rows, key=lambda row: row[:3]):
            indexes.setdefault(table, []).append(
                {
                    "name": self.normalize_name(name),
                    "unique": kind == "UNIQUE",
                    "column_names": [self.normalize_name(row[3]) for row in columns],
                }
            )
        return indexes

    def get_indexes(
        self, connection: Connection, table_name: str, schema: str | None = None, **kw: Any
    ) -> list[dict[str, Any]]:
        owner = self.denormalize_name(schema or self.default_schema_name)
        indexes = self._schema_indexes(connection, owner, info_cache=kw.get("info_cache"))
        return indexes.get(self.denormalize_name(table_name), [])

    @reflection.cache
    def _schema_constraints(
        self, connection: Connection, owner: str, **kw: Any
    ) -> dict[str, list[tuple[Any, ...]]]:
        # The driver's multi-table method caches results across connections.
        # Keep its per-table row contract but scope the cache to the Inspector.
        rows = connection.exec_driver_sql(
            "SELECT k.table_name, k.constraint_name, k.constraint_type, c.column_name, "
            "r.table_name, r.column_name, r.owner, c.position, r.position, k.delete_rule "
            "FROM user_constraints k JOIN user_cons_columns c "
            "ON c.owner = k.owner AND c.constraint_name = k.constraint_name "
            "LEFT JOIN user_cons_columns r ON r.owner = k.r_owner "
            "AND r.constraint_name = k.r_constraint_name AND r.position = c.position "
            "WHERE k.owner = ? AND k.constraint_type IN ('P', 'U', 'R') "
            "ORDER BY k.table_name, k.constraint_name, c.position",
            (owner,),
        )
        grouped: dict[str, list[tuple[Any, ...]]] = {}
        for row in rows:
            grouped.setdefault(row[0], []).append(tuple(row[1:]))
        return grouped

    def _get_constraint_data(
        self,
        connection: Connection,
        table_name: str,
        schema: str | None = None,
        dblink: str = "",
        **kw: Any,
    ) -> Any:
        owner = self.denormalize_name(schema or self.default_schema_name)
        if dblink or owner != self.denormalize_name(self.default_schema_name):
            return super()._get_constraint_data(connection, table_name, schema, dblink, **kw)
        return self._schema_constraints(connection, owner, **kw).get(table_name, [])

    def get_foreign_keys(
        self, connection: Connection, table_name: str, schema: str | None = None, **kw: Any
    ) -> list[dict[str, Any]]:
        keys: list[dict[str, Any]] = super().get_foreign_keys(connection, table_name, schema, **kw)
        if not keys:
            return keys
        # ALL_CONSTRAINTS carries DELETE_RULE only. Get the corresponding
        # ON UPDATE action from DM's generated DDL for this same table.
        ddl = connection.exec_driver_sql(
            "SELECT DBMS_METADATA.GET_DDL('TABLE', ?, ?) FROM DUAL",
            (
                self.denormalize_name(table_name),
                self.denormalize_name(schema or self.default_schema_name),
            ),
        ).scalar_one()
        for key in keys:
            if not key.get("name"):
                continue
            name = re.escape(self.denormalize_name(key["name"]))
            clause = re.search(
                rf'CONSTRAINT "{name}" FOREIGN KEY.*?(?=,\s*CONSTRAINT|[\r\n]|$)', ddl, re.I
            )
            if clause:
                # DM reports an immediate RESTRICT as NO ACTION and omits it
                # from the generated DDL. No deferred constraints are used here.
                if key["options"].get("ondelete") in {None, "NO ACTION"}:
                    key["options"]["ondelete"] = "RESTRICT"
                for action, rule in re.findall(
                    r"ON (DELETE|UPDATE) (CASCADE|RESTRICT|SET NULL|NO ACTION)", clause[0]
                ):
                    key["options"]["on" + action.lower()] = rule
        return keys
