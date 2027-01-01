"""OceanBase 向量后端。

设计(对齐 pgvector_store 的接入方式,单库部署):
- 使用向量侧专属 OceanBase ``SqlRuntime``；即使物理同库也不复用关系连接池。
- 每个逻辑 collection 映射为一张表,列从写入文档自动推断(向量列 → ``VECTOR(N)`` + HNSW cosine 索引;
  标量 → longtext/bigint/double/tinyint;其它 → json)。维度按首个向量长度确定(与 pgvector 一致)。
- kNN 使用余弦距离，分数为 1 减去距离的一半。带筛选条件时在 SQL WHERE 范围内精确排序。
  无筛选且有可用索引时，使用 ``ORDER BY ... APPROXIMATE``。
- V4.3.5 BP1 及以上的单列 NGRAM 全文索引使用 MATCH ... AGAINST，自然语言模式按 BM25 排序。

前置:OceanBase **V4.3.3+**,且租户需配 ``ob_vector_memory_limit_percentage>0`` 方可建/用向量索引;
未配置时索引创建失败 → 自动降级为精确检索(带告警),功能仍可用。
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any, cast

from pydantic import TypeAdapter
from sqlalchemy import text

from aimlab.sag._safe_error import safe_error_type
from aimlab.sag.config import OceanBaseConnectionConfig
from aimlab.sag.core.storage.index_schemas import (
    INDEX_SCHEMAS,
    MODE_INDEX_NAMES,
    StorageMode,
    VectorValue,
    declared_schema_document,
    dimensions_for_index,
    is_sql_vector_value,
    sql_schema_sample,
)
from aimlab.sag.core.storage.index_schemas import (
    is_vector as _is_vector,
)
from aimlab.sag.core.storage.lexical import split_lexical
from aimlab.sag.core.storage.oceanbase_lexical import OceanBaseFullText, ranked_matches
from aimlab.sag.core.storage.oceanbase_projection import (
    VECTOR_TABLE_OPTIONS,
    decode_vector,
    needs_split,
    select_columns,
)
from aimlab.sag.exceptions import (
    ConfigError,
    InvalidInputError,
    StorageModeError,
    StorageSchemaMismatchError,
)
from aimlab.sag.utils import get_logger

logger = get_logger("storage.oceanbase")

# Positive graph lookups must reach the index before applying a binary
# comparison. Prefix indexes preserve the full, unbounded stored identifiers.
_GRAPH_KEYS = frozenset({"event_id", "entity_id"})
_VECTOR_JSON = TypeAdapter(list[float])
_IDENT = re.compile(r"[^a-zA-Z0-9_]")


def _ident(name: str) -> str:
    """把索引/字段名规整为安全的 SQL 标识符(仅 [a-zA-Z0-9_])。"""
    return _IDENT.sub("_", name)


def _table_ident(index: str) -> str:
    """沿用既有逻辑索引名；storage_mode 不改写物理表名。"""
    return _ident(index)


def _vec_literal(vec: VectorValue) -> str:
    """OceanBase 向量字面量:字符串 ``'[f0,f1,...]'``。"""
    values = list(map(float, vec))
    # Do not allow a JSON serializer to replace a non-finite coordinate with null.
    if not all(map(math.isfinite, values)):
        raise InvalidInputError("OceanBase vectors require finite coordinates")
    return _VECTOR_JSON.dump_json(values).decode("ascii")


def _col_type(value: Any, *, declared: bool = False) -> str:
    if _is_vector(value, declared=declared):
        return f"VECTOR({len(value)})"
    if isinstance(value, bool):
        return "tinyint(1)"
    if isinstance(value, int):
        return "bigint"
    if isinstance(value, float):
        return "double"
    if isinstance(value, str):
        return "longtext"
    return "json"


def _select_columns(index: str, cols: Sequence[str], split_width: int | None = None) -> str:
    schema = INDEX_SCHEMAS.get(index)
    return select_columns(cols, schema.vector_fields if schema else (), split_width)


def _decode_row(index: str, row: dict[str, Any]) -> dict[str, Any]:
    schema = INDEX_SCHEMAS.get(index)
    if schema is not None:
        for field in schema.vector_fields:
            decode_vector(row, field)
        for field in (*schema.array_fields, *schema.object_fields):
            value = row.get(field)
            if isinstance(value, str | bytes):
                row[field] = json.loads(value)
    return row


def _doc_id(doc: dict[str, Any], explicit: str | None = None) -> str | None:
    did = (
        explicit
        or doc.get("_id")
        or doc.get("id")
        or doc.get("chunk_id")
        or doc.get("entity_id")
        or doc.get("event_id")
    )
    return str(did) if did is not None else None


class OceanBaseVectorStore:
    """OceanBase provider implementation owned by its public adapter."""

    def __init__(
        self,
        *,
        runtime: Any | None = None,
        storage_mode: str = "normal",
        embedding_dimensions: int | None = None,
        use_hnsw: bool = True,
    ) -> None:
        if storage_mode not in ("normal", "lite"):
            raise StorageModeError("storage_mode 必须是 normal 或 lite")
        self._storage_mode = cast(StorageMode, storage_mode)
        self._embedding_dimensions = embedding_dimensions
        self._runtime = runtime
        self._use_hnsw = use_hnsw
        self._ready_tables: set[str] = set()
        self._columns: dict[str, tuple[tuple[str, str], ...]] = {}
        self.fulltext = OceanBaseFullText()
        self._split_widths: dict[str, int | None] = {}
        self._approx_cols: set[str] = set()  # "table.col" 已成功建向量索引 → 可用 APPROXIMATE

    # ── 底层:向量侧专属 OceanBase runtime────────────────────
    def _engine(self) -> Any:
        if self._runtime is None:
            raise ConfigError("OceanBaseVectorStore 需要显式注入向量侧 SqlRuntime")
        return self._runtime.engine()

    async def schema_table_names(self) -> frozenset[str]:
        """列出当前 database 中已存在的 SAG 正式向量表。"""
        async with self._engine().connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema = DATABASE()"
                    )
                )
            ).fetchall()
        return frozenset(str(row[0]) for row in rows if str(row[0]) in INDEX_SCHEMAS)

    async def validate_declared_table(
        self, index: str, dimensions: int | None = None
    ) -> int | None:
        """只读校验已有 OceanBase 向量表的完整字段与维度。"""
        if index not in INDEX_SCHEMAS:
            return None
        table = _table_ident(index)
        self._columns.pop(table, None)
        self._ready_tables.discard(table)
        if not await self._table_exists(table):
            return None
        async with self._engine().connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT column_name, column_type, column_key "
                        "FROM information_schema.columns "
                        "WHERE table_schema = DATABASE() AND table_name = :table"
                    ),
                    {"table": table},
                )
            ).fetchall()

        actual = {
            str(name): (
                re.sub(r"^bigint\(\d+\)$", "bigint", str(type_name).lower()),
                str(column_key).upper(),
            )
            for name, type_name, column_key in rows
        }
        vector_dimensions: set[int] = set()
        for field in INDEX_SCHEMAS[index].vector_fields:
            type_name = actual.get(field, ("", ""))[0]
            match = re.fullmatch(r"vector\((\d+)\)", type_name)
            if match:
                vector_dimensions.add(int(match.group(1)))
        if dimensions is None:
            if len(vector_dimensions) != 1:
                raise StorageSchemaMismatchError(f"OceanBase 向量表 {table} 的向量维度无法唯一识别")
            dimensions = vector_dimensions.pop()

        expected_document = declared_schema_document(index, dimensions)
        expected = {"id": "varchar(255)"}
        expected.update(
            {
                field: _col_type(
                    value, declared=field in INDEX_SCHEMAS[index].vector_fields
                ).lower()
                for field, value in expected_document.items()
            }
        )
        diffs: list[str] = []
        for field, expected_type in expected.items():
            item = actual.get(field)
            if item is None:
                diffs.append(f"{table}.{field}: 缺少字段")
            elif item[0] != expected_type:
                diffs.append(f"{table}.{field}: 类型 {item[0]!r} != {expected_type!r}")
        if actual.get("id", ("", ""))[1] != "PRI":
            diffs.append(f"{table}.id: 缺少主键")
        # 存量表可能保留旧列（如已下线的 is_delete）；合同只约束当前声明字段，不拒绝列超集。
        if diffs:
            raise StorageSchemaMismatchError(
                f"OceanBase 向量表 {table} 不符合向量 schema 合同",
                diffs=diffs,
            )

        await self._load_vector_indexes(table)
        # A dimension probe must not authorize writes with a different model width.
        configured = dimensions_for_index(self._storage_mode, index, self._embedding_dimensions)
        if configured is None or configured == dimensions:
            self._columns[table] = tuple((key, kind) for key, (kind, _) in actual.items())
            self._ready_tables.add(table)
        return dimensions

    async def _load_vector_indexes(self, table: str) -> None:
        # SHOW INDEX reports the logical VECTOR column. information_schema.statistics
        # exposes the auxiliary BTREEs and generated columns instead.
        async with self._engine().connect() as conn:
            rows = (await conn.execute(text(f"SHOW INDEX FROM `{table}`"))).mappings().all()
            await self.fulltext.validate(conn, table, rows)
        self._approx_cols = {key for key in self._approx_cols if not key.startswith(f"{table}.")}
        for row in rows:
            if (
                row["Index_type"] == "VECTOR"
                and str(row["Comment"]).lower() == "available"
                and row.get("Visible", "YES") == "YES"
            ):
                self._approx_cols.add(f"{table}.{row['Column_name']}")

    async def detect_lexical_support(self) -> bool:
        """Inspect an existing vector database without creating tables or loading models."""
        names = await self.schema_table_names()
        async with self._engine().connect() as conn:
            if not await self.fulltext.supported(conn):
                return False
            for table in MODE_INDEX_NAMES[self._storage_mode]:
                if table not in names:
                    self.fulltext.forget(table)
                    continue
                try:
                    await self.fulltext.validate(conn, table)
                except StorageSchemaMismatchError:
                    return False
        return self.fulltext.unavailable_reason is None

    async def create_declared_table(self, index: str, dimensions: int) -> None:
        """仅在物理表完全不存在时创建当前模式的完整表。"""
        table = _table_ident(index)
        if not await self._table_exists(table):
            await self._ensure_table(index, declared_schema_document(index, dimensions))
        await self.validate_declared_table(index, dimensions)

    async def _split_width(self, table: str, columns: Sequence[str]) -> int | None:
        """Cache physical dimensions for legacy vector upserts and projections."""
        schema = INDEX_SCHEMAS.get(table)
        if schema is None or not (
            field := next((f for f in schema.vector_fields if f in columns), None)
        ):
            return None
        if table not in self._split_widths:
            async with self._engine().connect() as conn:
                version, column_type = (
                    await conn.execute(
                        text(
                            "SELECT OB_VERSION(), column_type FROM information_schema.columns "
                            "WHERE table_schema = DATABASE() AND table_name = :table AND column_name = :field"
                        ),
                        {"table": table, "field": field},
                    )
                ).one()
            width = re.fullmatch(r"vector\(([1-9]\d*)\)", str(column_type).lower())
            if not width:
                raise StorageSchemaMismatchError(f"OceanBase 向量列 {table}.{field} 维度不可用")
            self._split_widths[table] = int(width[1]) if needs_split(str(version)) else None
        return self._split_widths[table]

    # ── 纯 SQL 构建(可单测,不触发 I/O)───────────────────────
    @staticmethod
    def _vector_index_sql(table: str, col: str) -> str:
        return (
            f"CREATE VECTOR INDEX `v_{col}` ON `{table}`(`{col}`) WITH (distance=cosine, type=hnsw)"
        )

    @staticmethod
    def _upsert_sql(
        table: str,
        cols: list[str],
        placeholders: list[str],
        *,
        insert_only: bool = False,
        rebind: Sequence[str] = (),
    ) -> str:
        # Older OceanBase releases reject VALUES(vector_column) with error 4201.
        updates = ", ".join(
            f"`{c}` = :{c}" if c in rebind else f"`{c}` = VALUES(`{c}`)" for c in cols if c != "id"
        )
        cols_sql = ", ".join(f"`{c}`" for c in cols)
        if insert_only:
            return f"INSERT INTO `{table}` ({cols_sql}) VALUES ({', '.join(placeholders)})"
        if updates:
            return (
                f"INSERT INTO `{table}` ({cols_sql}) VALUES ({', '.join(placeholders)}) "
                f"ON DUPLICATE KEY UPDATE {updates}"
            )
        return (
            f"INSERT INTO `{table}` (`id`) VALUES (:id) ON DUPLICATE KEY UPDATE `id` = VALUES(`id`)"
        )

    def _knn_sql(
        self,
        table: str,
        col: str,
        select_cols: list[str],
        where: str,
        size: int,
        split_width: int | None = None,
    ) -> str:
        """Keep coordinates out of the SQLAlchemy statement cache.

        The MySQL driver sends a quoted constant for the query parameter, including
        for OceanBase's APPROXIMATE search.
        """
        select_sql = _select_columns(table, select_cols, split_width)
        predicate = f"`{col}` IS NOT NULL"
        where_sql = f"WHERE {where} AND {predicate}" if where else f"WHERE {predicate}"
        # OceanBase can trim the ANN candidates before applying the visibility
        # predicate. An excluded nearest neighbor must not consume the limit.
        approx = (
            "APPROXIMATE "
            if self._use_hnsw and not where and f"{table}.{col}" in self._approx_cols
            else ""
        )
        return (
            # _score 对齐 ES ``similarity="cosine"`` 的 (1 + cos) / 2 语义，
            # 见 index_schemas.cosine_distance_to_score。
            f"SELECT {select_sql}, "
            f"(1 - (LEAST(2, GREATEST(0, cosine_distance(`{col}`, :query_vector))) / 2)) AS _score "
            f"FROM `{table}` {where_sql} "
            f"ORDER BY cosine_distance(`{col}`, :query_vector) {approx}LIMIT {int(size)}"
        )

    def _translate_filter(self, fq: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
        params: dict[str, Any] = {}
        counter = [0]

        def _p(val: Any) -> str:
            counter[0] += 1
            key = f"f{counter[0]}"
            params[key] = val
            return key

        def _col(f: str) -> str:
            return "id" if f == "_id" else _ident(f.removesuffix(".keyword"))

        def _exact(col: str) -> str:
            # MySQL-mode default collations ignore case and trailing whitespace.
            return f"BINARY `{col}`" if col == "id" or col.endswith("_id") else f"`{col}`"

        def _match(col: str, comparison: str) -> str:
            predicate = f"{_exact(col)} {comparison}"
            if col in _GRAPH_KEYS:
                return f"(`{col}` {comparison} AND {predicate})"
            return predicate

        def _clause(node: Any, *, negate: bool = False) -> str:
            if not isinstance(node, dict):
                return ""
            # OceanBase 4.3 can expand NOT (tuple IN (...)) into thousands
            # of comparisons. Native NOT IN keeps the set lookup intact.
            membership = "NOT IN" if negate else "IN"
            for key, columns in (
                ("generation_pairs", ("source_id", "generation_id")),
                ("partition_sources", ("data_source_id", "source_id")),
                ("partition_generations", ("data_source_id", "source_id", "generation_id")),
            ):
                if key in node:
                    fields = ", ".join(_exact(c) for c in columns)
                    placeholders = ", ".join(
                        "(" + ", ".join(f":{_p(v)}" for v in row) + ")" for row in node[key]
                    )
                    return f"({fields}) {membership} ({placeholders})"
            if "terms" in node:
                ((f, vals),) = node["terms"].items()
                col = _col(f)
                values = list(vals)
                if not values:
                    return "1 = 1" if negate else "1 = 0"
                keys = ", ".join(f":{_p(v)}" for v in values)
                if negate:
                    # Never use a collation-folded NOT IN as a prefilter.
                    return f"{_exact(col)} NOT IN ({keys})"
                return _match(col, f"IN ({keys})")
            if negate:
                predicate = _clause(node)
                return f"NOT ({predicate})" if predicate else ""
            if "bool" in node:
                b = node["bool"]
                parts: list[str] = []
                for key in ("must", "filter"):
                    sub = b.get(key, [])
                    sub = sub if isinstance(sub, list) else [sub]
                    parts.extend(p for c in sub if (p := _clause(c)))
                should = b.get("should", [])
                should = should if isinstance(should, list) else [should]
                should_parts = [p for c in should if (p := _clause(c))]
                if should_parts:
                    msm = b.get("minimum_should_match", 0 if parts else 1)
                    if int(msm or 0) >= 1:
                        parts.append(" OR ".join(f"({p})" for p in should_parts))
                must_not = b.get("must_not", [])
                must_not = must_not if isinstance(must_not, list) else [must_not]
                parts.extend(p for c in must_not if (p := _clause(c, negate=True)))
                return " AND ".join(f"({p})" for p in parts) if parts else ""
            if "term" in node:
                ((f, v),) = node["term"].items()
                if isinstance(v, dict):
                    v = v.get("value")
                col = _col(f)
                if v is False:
                    return f"(`{col}` = 0 OR `{col}` IS NULL)"
                return _match(col, f"= :{_p(v)}")
            if "range" in node:
                ((f, conds),) = node["range"].items()
                col = _col(f)
                ops = {"gte": ">=", "gt": ">", "lte": "<=", "lt": "<"}
                return " AND ".join(
                    f"`{col}` {ops[op]} :{_p(v)}" for op, v in conds.items() if op in ops
                )
            if "exists" in node:
                return f"`{_col(node['exists']['field'])}` IS NOT NULL"
            return ""

        if not fq:
            return "", params
        return _clause(fq), params

    # ── 连通性 ──────────────────────────────────────────────
    async def ping(self) -> bool:
        try:
            async with self._engine().connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception as e:
            logger.error("OceanBase 连接检查失败", extra={"error_type": safe_error_type(e)})
            return False

    async def check_connection(self) -> bool:
        return await self.ping()

    # ── 建表 / 建列(按文档自动推断)─────────────────────────
    async def _ensure_table(self, index: str, document: dict[str, Any]) -> None:
        from aimlab.sag.exceptions import StorageError

        table = _table_ident(index)
        if table in self._ready_tables:
            return
        schema = INDEX_SCHEMAS.get(index)
        vector_fields = schema.vector_fields if schema else ()
        dimensions = dimensions_for_index(self._storage_mode, index, self._embedding_dimensions)
        if schema:
            if index not in MODE_INDEX_NAMES[self._storage_mode]:
                raise StorageError(f"storage_mode={self._storage_mode} 禁止访问向量表 {index}")
            dimensions = next(
                (
                    len(value)
                    for field in vector_fields
                    if _is_vector(value := document.get(field), declared=True)
                ),
                dimensions,
            )
            if dimensions is None:
                if await self.validate_declared_table(index) is not None:
                    return
                raise StorageError(f"无法确定 {index} 的向量维度")
            document = declared_schema_document(index, dimensions)
        if await self._table_exists(table):
            await self.validate_declared_table(index, dimensions)
            return
        # Create all columns in one DDL. A failed per-column ALTER sequence
        # otherwise leaves a partial table which a restart must reject.
        columns = ["`id` VARCHAR(255) COLLATE utf8mb4_bin PRIMARY KEY"]
        vector_columns = []
        for field, value in document.items():
            if field in ("_id", "id") or value is None:
                continue
            col = _ident(field)
            sql_type = _col_type(value, declared=field in vector_fields)
            columns.append(f"`{col}` {sql_type}")
            if sql_type.startswith("VECTOR("):
                vector_columns.append(col)
        async with self._engine().begin() as conn:
            if schema:
                columns.extend(
                    f"KEY `ix_{table}_{field}` (`{field}`(64))"
                    for field in schema.keyword_fields
                    if field in _GRAPH_KEYS
                )
            columns.extend(await self.fulltext.keys(conn, table))
            await conn.execute(
                text(
                    f"CREATE TABLE IF NOT EXISTS `{table}` ({', '.join(columns)}) DEFAULT CHARSET=utf8mb4 "
                    f"{VECTOR_TABLE_OPTIONS}"
                )
            )
            if self._use_hnsw:
                for col in vector_columns:
                    await self._try_create_vector_index(conn, table, col)
        self._ready_tables.add(table)

    async def _try_create_vector_index(self, conn: Any, table: str, col: str) -> None:
        """尝试建 HNSW 向量索引;失败(如租户未配 ob_vector_memory_limit_percentage)则降级精确。"""
        try:
            await conn.execute(text(self._vector_index_sql(table, col)))
            self._approx_cols.add(f"{table}.{col}")
        except Exception as e:
            logger.warning(
                "OceanBase 向量索引创建失败，使用精确检索。请检查版本对余弦索引、"
                "向量维度的支持以及租户的 ob_vector_memory_limit_percentage 配置。",
                extra={"error_type": safe_error_type(e)},
            )

    # ── 写入 ────────────────────────────────────────────────
    async def index_document(
        self,
        index: str,
        document: dict[str, Any],
        doc_id: str | None = None,
        routing: str | None = None,
    ) -> str:
        did = _doc_id(document, doc_id) or ""
        await self._write(index, [(did, document)])
        return did

    async def bulk_index(
        self,
        index: str,
        documents: list[dict[str, Any]],
        return_details: bool = False,
        routing: str | None = None,
        *,
        insert_only: bool = False,
    ) -> Any:
        rows: list[tuple[str, dict[str, Any]]] = []
        for d in documents:
            did = _doc_id(d)
            if did is None:
                continue
            rows.append((did, {k: v for k, v in d.items() if k != "_id"}))
        await self._write(index, rows, insert_only=insert_only)
        n = len(rows)
        if return_details:
            return {
                "success": True,
                "total": len(documents),
                "success_count": n,
                "error_count": 0,
                "errors": [],
            }
        return n

    async def _write(
        self, index: str, rows: list[tuple[str, dict[str, Any]]], *, insert_only: bool = False
    ) -> None:
        if not rows:
            return
        sample = sql_schema_sample(index, rows, self._storage_mode, self._embedding_dimensions)
        await self._ensure_table(index, sample)
        schema = INDEX_SCHEMAS.get(index)
        vector_fields = schema.vector_fields if schema else ()
        table = _table_ident(index)
        rebind = (
            vector_fields
            if not insert_only and await self._split_width(table, vector_fields)
            else ()
        )
        async with self._engine().begin() as conn:
            # Batch only adjacent rows of exactly the same shape. Omitted fields
            # and explicit NULL vectors have different semantics on updates.
            pending: list[dict[str, Any]] = []
            previous = ""
            for did, doc in rows:
                cols = ["id"]
                placeholders = [":id"]
                params: dict[str, Any] = {"id": did}
                for field, value in doc.items():
                    # An explicit null clears a stale embedding. Omitted fields stay untouched.
                    if field in ("_id", "id") or (value is None and field not in vector_fields):
                        continue
                    col = _ident(field)
                    cols.append(col)
                    if is_sql_vector_value(schema, field, value):
                        placeholders.append(f":{col}")
                        params[col] = _vec_literal(value)  # 字符串 → OB 转 VECTOR
                    elif isinstance(value, (list, dict)):
                        placeholders.append(f":{col}")
                        params[col] = json.dumps(value, ensure_ascii=False)
                    elif isinstance(value, (datetime, date)):
                        placeholders.append(f":{col}")
                        params[col] = value.isoformat()
                    else:
                        placeholders.append(f":{col}")
                        params[col] = value
                sql = self._upsert_sql(
                    table, cols, placeholders, insert_only=insert_only, rebind=rebind
                )
                # Older servers rebind vector values in the UPDATE suffix,
                # which aiomysql's multi-row INSERT optimization cannot repeat.
                if rebind or len(rows) == 1:
                    await conn.execute(text(sql), params)
                    continue
                if pending and (previous != sql or len(pending) >= 32):
                    await conn.execute(text(previous), pending)
                    pending = []
                previous = sql
                pending.append(params)
            if pending:
                await conn.execute(text(previous), pending)

    # ── kNN ─────────────────────────────────────────────────
    async def vector_search(
        self,
        index: str,
        field: str,
        vector: list[float],
        size: int = 10,
        filter_query: dict[str, Any] | None = None,
        routing: str | None = None,
        include_vector: bool = False,
    ) -> list[dict[str, Any]]:
        table = _table_ident(index)
        col = _ident(field)
        if table not in self._ready_tables and not await self._table_exists(table):
            return []
        where, params = self._translate_filter(filter_query)
        cols = await self._scalar_columns(table, include_vector)
        sql = self._knn_sql(table, col, cols, where, size, await self._split_width(table, cols))
        params["query_vector"] = _vec_literal(vector)
        async with self._engine().connect() as conn:
            result = await conn.execute(text(sql), params)
            return [_decode_row(index, dict(r._mapping)) for r in result.fetchall()]

    # ── search(列级 BM25 加权以及精确过滤)───────────
    @property
    def entity_batch_connection(self) -> OceanBaseConnectionConfig | None:
        """Only initialized stores with a verified full-text schema can share reads."""
        connection = getattr(self._runtime, "config", None)
        if (
            self.fulltext.unavailable_reason is None
            and "entity_vectors" in self._ready_tables
            and isinstance(connection, OceanBaseConnectionConfig)
        ):
            return connection
        return None

    async def entity_matches_by_source(
        self, needle: str, limit: int, sources: list[str]
    ) -> dict[str, list[dict[str, Any]]]:
        """Rank the entity repository's name query independently in each partition."""
        table = "entity_vectors"
        where, params = self._translate_filter({"terms": {"data_source_id": sources}})
        cols = await self._scalar_columns(table, False)
        sql = ranked_matches(
            table,
            needle,
            [("normalized_name", 3.0), ("name", 2.0)],
            params,
            projection=_select_columns(table, cols, await self._split_width(table, cols)),
            where=where,
            limit=int(limit),
            per_source=True,
        )
        results: dict[str, list[dict[str, Any]]] = {sid: [] for sid in sources}
        async with self._engine().connect() as conn:
            for row in await conn.execute(text(sql), params):
                hit = _decode_row(table, dict(row._mapping))
                results[hit["data_source_id"]].append(hit)
        return results

    async def search(
        self,
        index: str,
        query: dict[str, Any],
        size: int = 10,
        from_: int = 0,
        routing: str | None = None,
        return_full_response: bool = False,
        include_vector: bool = False,
        **kwargs: Any,
    ) -> Any:
        table = _table_ident(index)
        if table not in self._ready_tables and not await self._table_exists(table):
            return {"total": 0, "max_score": 0, "hits": []} if return_full_response else []
        where, params = self._translate_filter(query)
        sort = tuple(kwargs.pop("sort", ()))
        lexical = split_lexical(query)
        cols = await self._scalar_columns(table, include_vector)
        select_sql = _select_columns(index, cols, await self._split_width(table, cols))
        order_sql = ""
        if sort:
            parts: list[str] = []
            for field, direction in sort:
                col = _ident(field)
                parts.extend(
                    [
                        f"(`{col}` IS NULL) ASC",
                        f"`{col}` {'DESC' if direction == 'desc' else 'ASC'}",
                    ]
                )
            order_sql = "ORDER BY " + ", ".join(parts)
        if lexical is not None:
            if self.fulltext.unavailable_reason is not None:
                raise ConfigError(f"OceanBase 词法检索不可用: {self.fulltext.unavailable_reason}")
            sql = ranked_matches(
                table,
                *lexical,
                params,
                projection=select_sql,
                where=where,
                limit=int(size),
                offset=int(from_),
            )
        else:
            where_sql = f"WHERE {where}" if where else ""
            sql = (
                f"SELECT {select_sql} FROM `{table}` {where_sql} "
                f"{order_sql} LIMIT {int(size)} OFFSET {int(from_)}"
            )
        async with self._engine().connect() as conn:
            rows = [
                _decode_row(index, dict(r._mapping))
                for r in (await conn.execute(text(sql), params)).fetchall()
            ]
        scores = [float(row.pop("_score")) if lexical else 1.0 for row in rows]
        if not return_full_response:
            return rows
        return {
            "total": len(rows),
            "max_score": max(scores, default=0),
            "hits": [
                {"id": row.get("id"), "score": score, "source": row, "index": index}
                for row, score in zip(rows, scores, strict=True)
            ],
        }

    # ── 元信息 ──────────────────────────────────────────────
    async def _table_exists(self, table: str) -> bool:
        async with self._engine().connect() as conn:
            r = await conn.execute(
                text(
                    "SELECT COUNT(*) FROM information_schema.tables "
                    "WHERE table_name = :t AND table_schema = DATABASE()"
                ),
                {"t": table},
            )
            return bool(r.scalar())

    async def _scalar_columns(self, table: str, include_vector: bool) -> list[str]:
        # Projections belong to this runtime and generation. Reuse only
        # after creation or full schema validation, never across a drop.
        columns = self._columns.get(table)
        if columns is None:
            async with self._engine().connect() as conn:
                rows = await conn.execute(
                    text(
                        "SELECT column_name, data_type FROM information_schema.columns "
                        "WHERE table_name = :t AND table_schema = DATABASE()"
                    ),
                    {"t": table},
                )
                columns = tuple((str(c), str(dtype)) for c, dtype in rows.fetchall())
            if table in self._ready_tables:
                self._columns[table] = columns
        return [
            c for c, dtype in columns if include_vector or not dtype.lower().startswith("vector")
        ]

    async def count_documents(self, index: str, query: dict[str, Any] | None = None) -> int:
        table = _table_ident(index)
        if table not in self._ready_tables and not await self._table_exists(table):
            return 0
        where, params = self._translate_filter(query)
        where_sql = f"WHERE {where}" if where else ""
        async with self._engine().connect() as conn:
            r = await conn.execute(text(f"SELECT count(*) FROM `{table}` {where_sql}"), params)
            return int(r.scalar() or 0)

    async def get_document(self, index: str, doc_id: str) -> dict[str, Any] | None:
        rows = await self.get_documents(index, [doc_id], include_vector=False)
        return rows[0] if rows else None

    async def get_documents(
        self,
        index: str,
        doc_ids: Sequence[str],
        *,
        include_vector: bool = False,
        fields: Sequence[str] | None = None,
        routing: str | None = None,
        required_fields: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        table = _table_ident(index)
        if not doc_ids or (table not in self._ready_tables and not await self._table_exists(table)):
            return []
        if fields is not None and include_vector and index in INDEX_SCHEMAS:
            declared = INDEX_SCHEMAS[index].vector_fields
            cols = [name for name in ("id", "data_source_id", *declared) if name in fields]
        else:
            cols = await self._scalar_columns(table, include_vector)
            if fields is not None:
                cols = [name for name in cols if name in fields]
        # Check exact IDs even when the caller omitted them from the projection.
        hidden_id = "id" not in cols
        if hidden_id:
            cols.insert(0, "id")
        select_sql = _select_columns(index, cols, await self._split_width(table, cols))
        params = {f"id{i}": value for i, value in enumerate(doc_ids)}
        placeholders = ", ".join(f":{key}" for key in params)
        # Keep the PK lookup usable, then exclude collation aliases.
        required = "".join(f" AND `{_ident(name)}` IS NOT NULL" for name in required_fields)
        sql = f"SELECT {select_sql} FROM `{table}` WHERE `id` IN ({placeholders}){required}"
        wanted = set(doc_ids)
        async with self._engine().connect() as conn:
            rows = (await conn.execute(text(sql), params)).mappings().all()
        documents = [_decode_row(index, dict(row)) for row in rows if row["id"] in wanted]
        if hidden_id:
            for document in documents:
                del document["id"]
        return documents

    async def delete_partition(self, index: str, data_source_id: str) -> int:
        table = _table_ident(index)
        # A MySQL-compatible collation may fold case or ignore trailing spaces.
        async with self._engine().begin() as conn:
            result = await conn.execute(
                text(f"DELETE FROM `{table}` WHERE BINARY `data_source_id` = BINARY :source"),
                {"source": data_source_id},
            )
            return int(result.rowcount)

    async def delete_document(self, index: str, doc_id: str) -> bool:
        table = _table_ident(index)
        if not await self._table_exists(table):
            return False
        async with self._engine().begin() as conn:
            await conn.execute(
                text(f"DELETE FROM `{table}` WHERE `id` = :id AND BINARY `id` = :id"),
                {"id": doc_id},
            )
        return True

    async def update_document(self, index: str, doc_id: str, update_data: dict[str, Any]) -> bool:
        if await self.get_document(index, doc_id) is None:
            return False
        await self._write(index, [(doc_id, {**update_data, "id": doc_id})])
        return True

    async def create_index(self, *args: Any, **kwargs: Any) -> bool:
        return True  # 表按需自动创建

    async def index_exists(self, index: str) -> bool:
        return await self._table_exists(_table_ident(index))

    async def delete_index(self, index: str) -> bool:
        async with self._engine().begin() as conn:
            await conn.execute(text(f"DROP TABLE IF EXISTS `{_table_ident(index)}`"))
        self._ready_tables.discard(_table_ident(index))
        self._columns.pop(_table_ident(index), None)
        self._split_widths.pop(_table_ident(index), None)
        self.fulltext.forget(index)
        self._approx_cols = {
            key for key in self._approx_cols if not key.startswith(f"{_table_ident(index)}.")
        }
        return True

    async def close(self) -> None:
        return None
