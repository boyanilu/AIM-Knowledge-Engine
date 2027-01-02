"""pgvector 向量后端。

设计:
- 使用向量侧专属 PostgreSQL ``SqlRuntime``；即使物理同库也不复用关系连接池。
- 每个逻辑 collection 映射为一张表,列从写入文档自动推断(向量列 → ``vector(N)``,支持时建 HNSW 索引;
  标量 → text/bigint/double/boolean;其它 → jsonb)。
- kNN 使用余弦距离，``_score = 1 - 距离 / 2``。无过滤时按距离排序，可使用 HNSW。
  有过滤时将 filter_query 翻译为 SQL WHERE，在符合条件的行内按分数精确排序。
- BM25/词法（``search`` 的 match）退化为 ``ILIKE`` 排序，因此不声明真词法能力。
"""

from __future__ import annotations

import json
import re
from array import array
from collections.abc import Collection, Sequence
from datetime import UTC, date, datetime
from typing import Any, cast

from pydantic_core import to_json
from sqlalchemy import bindparam, text

from aimlab.sag._safe_error import safe_error_type
from aimlab.sag.core.storage.index_schemas import (
    INDEX_SCHEMAS,
    StorageMode,
    VectorValue,
    is_sql_vector_value,
    sql_schema_sample,
)
from aimlab.sag.core.storage.index_schemas import is_vector as _is_vector
from aimlab.sag.exceptions import ConfigError, InvalidInputError, StorageModeError
from aimlab.sag.utils import get_logger

logger = get_logger("storage.pgvector")

_IDENT = re.compile(r"[^a-zA-Z0-9_]")

# pgvector limits HNSW on full-precision vector columns to 2,000 dimensions.
# Wider vectors use the same cosine query with an exact scan, without lossy casts.
_HNSW_MAX_DIMENSIONS = 2_000
_INSERT_BATCH_SIZE = 128


def _ident(name: str) -> str:
    """把索引/字段名规整为安全的 SQL 标识符。"""
    return _IDENT.sub("_", name)


def _table_ident(index: str) -> str:
    """沿用既有逻辑索引名；storage_mode 不改写物理表名。"""
    return _ident(index)


def _vec_literal(vec: VectorValue) -> str:
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def _utc_bound(value: Any) -> datetime:
    """Bind ISO dates and datetimes consistently with SqlRuntime's UTC session."""
    try:
        dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    except ValueError as exc:
        raise InvalidInputError("Expected an ISO-8601 date or timestamp") from exc
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _comparison_column(col: str, dates: Sequence[str]) -> str:
    """Existing tables keep ISO strings, potentially with mixed UTC offsets."""
    if col in dates:
        return f"""CAST(NULLIF("{col}", '') AS timestamptz)"""
    return f'"{col}"'


def _decode_vectors(
    index: str, rows: list[dict[str, Any]], columns: Collection[str] | None = None
) -> None:
    """Without a pgvector codec, asyncpg returns vector columns as text."""
    if columns is None:
        schema = INDEX_SCHEMAS.get(index)
        if schema is None:
            return
        columns = schema.vector_fields
    for row in rows:
        for col in columns:
            if isinstance(value := row.get(col), str):
                row[col] = array("f", json.loads(value)).tolist()


def _col_type(value: Any, *, declared: bool = False) -> str:
    if _is_vector(value, declared=declared):
        return f"vector({len(value)})"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "bigint"
    if isinstance(value, float):
        return "double precision"
    if isinstance(value, str):
        return "text"
    return "jsonb"


class PgVectorStore:
    """pgvector provider implementation owned by ``PgVectorStoreAdapter``."""

    def __init__(
        self,
        *,
        runtime: Any | None = None,
        storage_mode: str = "normal",
        embedding_dimensions: int | None = None,
    ) -> None:
        if storage_mode not in ("normal", "lite"):
            raise StorageModeError("storage_mode 必须是 normal 或 lite")
        self._storage_mode = cast(StorageMode, storage_mode)
        self._embedding_dimensions = embedding_dimensions
        self._runtime = runtime
        self._ready_tables: set[str] = set()
        self._columns: dict[str, dict[str, str]] = {}

    # ── 底层:向量侧专属 PostgreSQL runtime──────────────────
    def _engine(self) -> Any:
        if self._runtime is None:
            raise ConfigError("PgVectorStore 需要显式注入向量侧 SqlRuntime")
        return self._runtime.engine()

    async def schema_table_names(self) -> frozenset[str]:
        """列出当前 schema 中已存在的 SAG 正式向量表。"""
        async with self._engine().connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema = current_schema()"
                    )
                )
            ).fetchall()
        return frozenset(str(row[0]) for row in rows if str(row[0]) in INDEX_SCHEMAS)

    async def validate_declared_table(
        self, index: str, dimensions: int | None = None
    ) -> int | None:
        """只读校验已有 pgvector 表的完整字段、维度与 HNSW 索引。"""
        from aimlab.sag.core.storage.index_schemas import (
            declared_schema_document,
            dimensions_for_index,
        )
        from aimlab.sag.exceptions import StorageSchemaMismatchError

        if index not in INDEX_SCHEMAS:
            return None
        table = _table_ident(index)
        self._ready_tables.discard(table)
        self._columns.pop(table, None)
        if not await self._table_exists(table):
            return None

        async with self._engine().connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT a.attname, pg_catalog.format_type(a.atttypid, a.atttypmod) "
                        "FROM pg_catalog.pg_attribute a "
                        "JOIN pg_catalog.pg_class c ON c.oid = a.attrelid "
                        "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
                        "WHERE n.nspname = current_schema() AND c.relname = :table "
                        "AND a.attnum > 0 AND NOT a.attisdropped"
                    ),
                    {"table": table},
                )
            ).fetchall()
            index_rows = (
                await conn.execute(
                    text(
                        "SELECT pg_get_indexdef(i.indexrelid) FROM pg_catalog.pg_index i "
                        "JOIN pg_catalog.pg_class c ON c.oid = i.indrelid "
                        "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
                        "WHERE n.nspname = current_schema() AND c.relname = :table "
                        "AND i.indisvalid AND i.indpred IS NULL"
                    ),
                    {"table": table},
                )
            ).fetchall()

        actual = {str(name): str(type_name).lower() for name, type_name in rows}
        vector_dimensions: set[int] = set()
        vector_fields = INDEX_SCHEMAS[index].vector_fields
        for field in vector_fields:
            type_name = actual.get(field, "")
            match = re.fullmatch(r"vector\((\d+)\)", type_name)
            if match:
                vector_dimensions.add(int(match.group(1)))
        if dimensions is None:
            if len(vector_dimensions) != 1:
                raise StorageSchemaMismatchError(f"pgvector 表 {table} 的向量维度无法唯一识别")
            dimensions = vector_dimensions.pop()

        expected_document = declared_schema_document(index, dimensions)
        expected = {"id": "text"}
        expected.update(
            {
                _ident(field): _col_type(value, declared=field in vector_fields).lower()
                for field, value in expected_document.items()
            }
        )
        diffs: list[str] = []
        for field, expected_type in expected.items():
            actual_type = actual.get(field)
            if actual_type is None:
                diffs.append(f"{table}.{field}: 缺少字段")
            elif actual_type != expected_type:
                diffs.append(f"{table}.{field}: 类型 {actual_type!r} != {expected_type!r}")
        # 存量表可能保留旧列（如已下线的 is_delete）；合同只约束当前声明字段，不拒绝列超集。

        index_defs = [str(row[0]).lower() for row in index_rows]
        for field in vector_fields:
            has_hnsw = any(
                " using hnsw " in definition
                and "vector_cosine_ops" in definition
                and re.search(rf"[\"(]{re.escape(field)}[\" )]", definition)
                for definition in index_defs
            )
            if dimensions <= _HNSW_MAX_DIMENSIONS and not has_hnsw:
                diffs.append(f"{table}.{field}: 缺少 cosine HNSW 索引")
        diffs.extend(self._secondary_index_diffs(index, index_defs))
        if diffs:
            raise StorageSchemaMismatchError(
                f"pgvector 表 {table} 不符合向量 schema 合同", diffs=diffs
            )
        # Physical inspection may intentionally use no hint, e.g. before a model switch.
        configured = dimensions_for_index(self._storage_mode, index, self._embedding_dimensions)
        if configured is None or configured == dimensions:
            self._ready_tables.add(table)
            self._columns[table] = actual
        return dimensions

    def _secondary_index_diffs(self, index: str, definitions: Sequence[str]) -> list[str]:
        """Subclasses may require additional indexes before accepting a table."""
        return []

    async def _create_secondary_indexes(self, conn: Any, index: str, table: str) -> None:
        """Create provider-specific indexes within the vector table's DDL transaction."""

    async def create_declared_table(self, index: str, dimensions: int) -> None:
        """仅在物理表完全不存在时创建当前模式的完整表。"""
        from aimlab.sag.core.storage.index_schemas import declared_schema_document

        table = _table_ident(index)
        if not await self._table_exists(table):
            await self._ensure_table(index, declared_schema_document(index, dimensions))
        await self.validate_declared_table(index, dimensions)

    async def ping(self) -> bool:
        try:
            async with self._engine().connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception as e:
            logger.error("pgvector 连接检查失败", extra={"error_type": safe_error_type(e)})
            return False

    # ── 建表 / 建列(按文档自动推断)─────────────────────────
    async def _ensure_table(self, index: str, document: dict[str, Any]) -> None:
        from aimlab.sag.core.storage.index_schemas import (
            MODE_INDEX_NAMES,
            declared_schema_document,
            dimensions_for_index,
        )
        from aimlab.sag.exceptions import StorageError

        mode = self._storage_mode
        if index in INDEX_SCHEMAS and index not in MODE_INDEX_NAMES[mode]:
            raise StorageError(f"storage_mode={mode} 禁止访问向量表 {index}")
        table = _table_ident(index)
        schema_document = document
        vector_fields: tuple[str, ...] = ()
        if index in INDEX_SCHEMAS:
            if table in self._ready_tables:
                return
            vector_fields = INDEX_SCHEMAS[index].vector_fields
            dimensions = next(
                (
                    len(value)
                    for field in vector_fields
                    if _is_vector(value := document.get(field), declared=True)
                ),
                dimensions_for_index(mode, index, self._embedding_dimensions),
            )
            # A NULL update has no vector for PostgreSQL to check against the column.
            if await self.validate_declared_table(index, dimensions) is not None:
                return
            if dimensions is None:
                raise StorageError(f"无法确定 {index} 的向量维度")
            # A null or a long numeric metadata array must not change a declared column type.
            schema_document = {**document, **declared_schema_document(index, dimensions)}
        table_existed = await self._table_exists(table)

        async with self._engine().begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.execute(text(f'CREATE TABLE IF NOT EXISTS "{table}" (id text PRIMARY KEY)'))
            # 读现有列
            existing = {
                r[0]
                for r in (
                    await conn.execute(
                        text(
                            "SELECT column_name FROM information_schema.columns "
                            "WHERE table_schema = current_schema() AND table_name = :t"
                        ),
                        {"t": table},
                    )
                ).fetchall()
            }
            for field, value in schema_document.items():
                if field in ("_id", "id") or value is None:
                    continue
                col = _ident(field)
                if col in existing:
                    continue
                if table_existed:
                    from aimlab.sag.exceptions import StorageSchemaMismatchError

                    raise StorageSchemaMismatchError(
                        f"pgvector 表 {table} 已存在但缺少字段 {col}；包不会执行 ALTER"
                    )
                declared = field in vector_fields
                sql_type = _col_type(value, declared=declared)
                await conn.execute(
                    text(f'ALTER TABLE "{table}" ADD COLUMN IF NOT EXISTS "{col}" {sql_type}')
                )
                if _is_vector(value, declared=declared) and len(value) <= _HNSW_MAX_DIMENSIONS:
                    await conn.execute(
                        text(
                            f'CREATE INDEX IF NOT EXISTS "{table}_{col}_hnsw" ON "{table}" '
                            f'USING hnsw ("{col}" vector_cosine_ops)'
                        )
                    )
            await self._create_secondary_indexes(conn, index, table)
        self._ready_tables.add(table)

    # ── 写入 ────────────────────────────────────────────────
    async def index_document(
        self,
        index: str,
        document: dict[str, Any],
        doc_id: str | None = None,
        routing: str | None = None,
    ) -> str:
        did = doc_id or document.get("_id") or document.get("id") or ""
        await self._write(index, [(str(did), document)])
        return str(did)

    async def bulk_index(
        self,
        index: str,
        documents: list[dict[str, Any]],
        return_details: bool = False,
        routing: str | None = None,
        *,
        insert_only: bool = False,
    ) -> Any:
        rows = []
        for d in documents:
            did = (
                d.get("_id")
                or d.get("id")
                or d.get("chunk_id")
                or d.get("entity_id")
                or d.get("event_id")
            )
            if did is None:
                continue
            rows.append((str(did), {k: v for k, v in d.items() if k != "_id"}))
        conflicts = await self._write(index, rows, insert_only=insert_only)
        n = len(rows) - len(conflicts)
        if return_details:
            return {
                "success": not conflicts,
                "total": len(documents),
                "success_count": n,
                "error_count": len(conflicts),
                "errors": [{"id": did} for did in conflicts],
            }
        return n

    async def _write(
        self, index: str, rows: list[tuple[str, dict[str, Any]]], *, insert_only: bool = False
    ) -> list[str]:
        """Return IDs that were already present for insert-only requests."""
        if not rows:
            return []
        sample = sql_schema_sample(index, rows, self._storage_mode, self._embedding_dimensions)
        await self._ensure_table(index, sample)
        table = _table_ident(index)
        schema = INDEX_SCHEMAS.get(index)
        conflicts: list[str] = []
        async with self._engine().begin() as conn:
            if insert_only and schema is not None:
                # Keep unknown columns on the ordinary path so they cannot be
                # silently discarded by json_populate_recordset.
                names = ("id", *schema.all_fields())
                allowed = set(names)
                if all(doc.keys() <= allowed for _, doc in rows):
                    return await self._insert_declared(conn, table, names, rows)
            for did, doc in rows:
                cols = ["id"]
                placeholders = [":id"]
                params: dict[str, Any] = {"id": did}
                for field, value in doc.items():
                    # Explicit null clears a previous value, including generation
                    # IDs, metadata and embeddings. Omitted fields stay untouched.
                    if field in ("_id", "id"):
                        continue
                    col = _ident(field)
                    cols.append(f'"{col}"')
                    if is_sql_vector_value(schema, field, value):
                        placeholders.append(f"(:{col})::vector")
                        params[col] = _vec_literal(value)
                    elif isinstance(value, (list, dict)):
                        placeholders.append(f"(:{col})::jsonb")
                        params[col] = json.dumps(value, ensure_ascii=False)
                    else:
                        placeholders.append(f":{col}")
                        params[col] = value.isoformat() if isinstance(value, date) else value
                updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != "id")
                sql = (
                    f'INSERT INTO "{table}" ({", ".join(cols)}) VALUES ({", ".join(placeholders)})'
                )
                if insert_only:
                    sql += " ON CONFLICT (id) DO NOTHING"
                else:
                    sql += " ON CONFLICT (id) " + (
                        f"DO UPDATE SET {updates}" if updates else "DO NOTHING"
                    )
                result = await conn.execute(text(sql), params)
                if insert_only and result.rowcount == 0:
                    conflicts.append(did)
        return conflicts

    @staticmethod
    async def _insert_declared(
        conn: Any,
        table: str,
        names: Sequence[str],
        rows: Sequence[tuple[str, dict[str, Any]]],
    ) -> list[str]:
        """Let PostgreSQL parse typed vectors, lists and objects in bounded batches."""
        fields = ", ".join(f'"{name}"' for name in names)
        statement = text(
            f'INSERT INTO "{table}" ({fields}) SELECT {fields} FROM '
            f'json_populate_recordset(NULL::"{table}", CAST(:docs AS JSON)) '
            "ON CONFLICT (id) DO NOTHING RETURNING id"
        )
        conflicts: list[str] = []
        for start in range(0, len(rows), _INSERT_BATCH_SIZE):
            batch = rows[start : start + _INSERT_BATCH_SIZE]
            docs = to_json(
                [dict(doc, id=did) for did, doc in batch], inf_nan_mode="constants"
            ).decode()
            result = await conn.execute(statement, {"docs": docs})
            inserted = set(result.scalars())
            for did, _ in batch:
                if did in inserted:
                    inserted.remove(did)
                else:
                    conflicts.append(did)
        return conflicts

    # ── filter_query(ES) → SQL WHERE ──────────────────────
    def _translate_filter(
        self, fq: dict[str, Any] | None, *, index: str = ""
    ) -> tuple[str, dict[str, Any]]:
        schema = INDEX_SCHEMAS.get(index)
        arrays = schema.array_fields if schema else ()
        dates = schema.datetime_fields if schema else ()
        params: dict[str, Any] = {}

        def _p(val: Any) -> str:
            key = f"f{len(params) + 1}"
            params[key] = val
            return key

        def _name(field: str) -> str:
            return "id" if field == "_id" else _ident(field.removesuffix(".keyword"))

        def _bound(col: str, value: Any) -> str:
            return _p(_utc_bound(value) if col in dates else value)

        def _overlap(col: str, values: list[Any]) -> str:
            # IS TRUE treats NULL as no match even under negation. COALESCE
            # prevents pg_search 0.28 from planning the BM25 scan here.
            return f'("{col}" ?| CAST(:{_p(values)} AS text[])) IS TRUE'

        def _clause(node: Any) -> str:
            if not isinstance(node, dict):
                return ""
            if "generation_pairs" in node:
                sources, generations = zip(*node["generation_pairs"], strict=True)
                return (
                    '("source_id", "generation_id") IN (SELECT * FROM unnest('
                    f"CAST(:{_p(list(sources))} AS varchar[]), "
                    f"CAST(:{_p(list(generations))} AS varchar[])))"
                )
            if "bool" in node:
                body = node["bool"]
                parts: list[str] = []
                for key in ("must", "filter"):
                    children = body.get(key, [])
                    children = children if isinstance(children, list) else [children]
                    parts.extend(part for child in children if (part := _clause(child)))
                should = body.get("should", [])
                should = should if isinstance(should, list) else [should]
                should_parts = [part for child in should if (part := _clause(child))]
                if "should" in body:
                    minimum = body.get("minimum_should_match", 0 if parts else 1)
                    if int(minimum or 0) >= 1:
                        parts.append(" OR ".join(f"({part})" for part in should_parts) or "FALSE")
                must_not = body.get("must_not", [])
                must_not = must_not if isinstance(must_not, list) else [must_not]
                parts.extend(f"NOT ({part})" for child in must_not if (part := _clause(child)))
                return " AND ".join(f"({p})" for p in parts) if parts else "TRUE"
            if "term" in node:
                ((f, v),) = node["term"].items()
                if isinstance(v, dict):
                    v = v.get("value")
                col = _name(f)
                if v is None:
                    return f'"{col}" IS NULL'
                if col in arrays:
                    return _overlap(col, [v])
                if v is False:
                    return f'("{col}" = false OR "{col}" IS NULL)'
                return f"{_comparison_column(col, dates)} = :{_bound(col, v)}"
            if "terms" in node:
                ((f, vals),) = node["terms"].items()
                col = _name(f)
                if not vals:
                    return "FALSE"
                if col in arrays:
                    return _overlap(col, list(vals))
                values = [_utc_bound(v) for v in vals] if col in dates else list(vals)
                return f"{_comparison_column(col, dates)} = ANY(:{_p(values)})"
            if "range" in node:
                ((f, conditions),) = node["range"].items()
                col = _name(f)
                operators = {"gte": ">=", "gt": ">", "lte": "<=", "lt": "<"}
                return " AND ".join(
                    f"{_comparison_column(col, dates)} {operators[operator]} :{_bound(col, value)}"
                    for operator, value in conditions.items()
                    if operator in operators
                )
            if "exists" in node:
                col = _name(node["exists"]["field"])
                return f"{_comparison_column(col, dates)} IS NOT NULL"
            return ""

        if not fq:
            return "", params
        return _clause(fq), params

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
        where, params = self._translate_filter(filter_query, index=index)
        params["qv"] = _vec_literal(vector)
        cols = await self._scalar_columns(table, include_vector)
        select_cols = self._projection(table, cols)
        # PostgreSQL GREATEST ignores NULL. A missing vector would score 1.0.
        where_sql = f'WHERE "{col}" IS NOT NULL'
        if where:
            where_sql += f" AND ({where})"
        # HNSW applies filters after fetching approximate candidates. Rank the
        # visible rows by score, keeping the indexable distance for unfiltered kNN.
        order_by = "_score DESC, id" if where else f'"{col}" <=> (:qv)::vector'
        sql = (
            # _score 对齐 ES ``similarity="cosine"`` 的 (1 + cos) / 2 语义，
            # 见 index_schemas.cosine_distance_to_score。
            f"SELECT {select_cols}, "
            f'1 - (LEAST(2, GREATEST(0, "{col}" <=> (:qv)::vector)) / 2) AS _score '
            f'FROM "{table}" {where_sql} '
            f"ORDER BY {order_by} LIMIT {int(size)}"
        )
        async with self._engine().connect() as conn:
            result = await conn.execute(text(sql), params)
            rows = [dict(r._mapping) for r in result.fetchall()]
        if include_vector:
            _decode_vectors(index, rows)
        return rows

    # ── search(ES DSL 子集:match → ILIKE;term/terms 过滤)──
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
        where, params = self._translate_filter(query, index=index)
        sort = tuple(kwargs.pop("sort", ()))
        order = ""
        # match 子句 → ILIKE 排序
        match = self._extract_match(query)
        if match:
            f, txt = match
            params["m"] = f"%{txt}%"
            like_col = _ident(f)
            match_where = f'"{like_col}" ILIKE :m'
            where = f"({where}) AND {match_where}" if where else match_where
        if sort:
            schema = INDEX_SCHEMAS.get(index)
            dates = schema.datetime_fields if schema else ()
            order = "ORDER BY " + ", ".join(
                f"{_comparison_column(_ident(field), dates)} {'DESC' if direction == 'desc' else 'ASC'} NULLS LAST"
                for field, direction in sort
            )
        cols = await self._scalar_columns(table, include_vector)
        select_cols = self._projection(table, cols)
        where_sql = f"WHERE {where}" if where else ""
        sql = f'SELECT {select_cols} FROM "{table}" {where_sql} {order} LIMIT {int(size)} OFFSET {int(from_)}'
        async with self._engine().connect() as conn:
            rows = [dict(r._mapping) for r in (await conn.execute(text(sql), params)).fetchall()]
        if include_vector:
            _decode_vectors(index, rows)
        if return_full_response:
            return {
                "total": len(rows),
                "max_score": 1.0 if rows else 0,
                "hits": [
                    {"id": r.get("id"), "score": 1.0, "source": r, "index": index} for r in rows
                ],
            }
        return rows

    @staticmethod
    def _extract_match(query: dict[str, Any] | None) -> tuple[str, str] | None:
        if not query:
            return None
        if "match" in query:
            ((f, v),) = query["match"].items()
            return f, str(v)
        if "bool" in query:
            for c in query["bool"].get("must", []):
                if "match" in c:
                    ((f, v),) = c["match"].items()
                    return f, str(v)
        return None

    # ── 元信息 ──────────────────────────────────────────────
    async def _table_exists(self, table: str) -> bool:
        async with self._engine().connect() as conn:
            r = await conn.execute(
                text("SELECT to_regclass(quote_ident(current_schema()) || '.' || quote_ident(:t))"),
                {"t": table},
            )
            return r.scalar() is not None

    async def _scalar_columns(self, table: str, include_vector: bool) -> list[str]:
        if table in self._ready_tables and (columns := self._columns.get(table)):
            return [
                c for c, kind in columns.items() if include_vector or not kind.startswith("vector(")
            ]
        async with self._engine().connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT column_name, udt_name FROM information_schema.columns "
                        "WHERE table_schema = current_schema() AND table_name = :t"
                    ),
                    {"t": table},
                )
            ).fetchall()
        return [c for c, udt in rows if include_vector or udt != "vector"]

    def _projection(self, table: str, columns: Sequence[str]) -> str:
        """Use asyncpg's binary float32 array codec for verified vector columns."""
        types = self._columns.get(table, {})
        return ", ".join(
            f'CAST("{col}" AS REAL[]) AS "{col}"'
            if types.get(col, "").startswith("vector(")
            else f'"{col}"'
            for col in columns
        )

    async def count_documents(self, index: str, query: dict[str, Any] | None = None) -> int:
        table = _table_ident(index)
        if not await self._table_exists(table):
            return 0
        where, params = self._translate_filter(query, index=index)
        where_sql = f"WHERE {where}" if where else ""
        async with self._engine().connect() as conn:
            r = await conn.execute(text(f'SELECT count(*) FROM "{table}" {where_sql}'), params)
            return int(r.scalar() or 0)

    async def get_document(self, index: str, doc_id: str) -> dict[str, Any] | None:
        table = _table_ident(index)
        if not await self._table_exists(table):
            return None
        cols = await self._scalar_columns(table, include_vector=False)
        select_cols = ", ".join(f'"{c}"' for c in cols)
        async with self._engine().connect() as conn:
            r = await conn.execute(
                text(f'SELECT {select_cols} FROM "{table}" WHERE id = :id'), {"id": doc_id}
            )
            row = r.fetchone()
            return dict(row._mapping) if row else None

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
        """Batch-read rows, including explicit vector values only for VectorStore reads."""
        if not doc_ids:
            return []
        table = _table_ident(index)
        if table not in self._ready_tables and not await self._table_exists(table):
            return []
        if fields is not None and include_vector and index in INDEX_SCHEMAS:
            declared = INDEX_SCHEMAS[index].vector_fields
            cols = [name for name in ("id", "data_source_id", *declared) if name in fields]
            vector_cols = set(cols).intersection(declared)
        else:
            cols = await self._scalar_columns(table, include_vector=include_vector)
            scalar_cols = (
                set(await self._scalar_columns(table, include_vector=False))
                if include_vector
                else set(cols)
            )
            if fields is not None:
                cols = [name for name in cols if name in fields]
            vector_cols = set(cols) - scalar_cols
        select_cols = self._projection(table, cols)
        required = "".join(f' AND "{_ident(name)}" IS NOT NULL' for name in required_fields)
        statement = text(
            f'SELECT {select_cols} FROM "{table}" WHERE id IN :ids{required}'
        ).bindparams(bindparam("ids", expanding=True))
        async with self._engine().connect() as conn:
            result = await conn.execute(statement, {"ids": list(doc_ids)})
            rows = [dict(row._mapping) for row in result.fetchall()]
        _decode_vectors(index, rows, vector_cols)
        return rows

    async def delete_partition(self, index: str, data_source_id: str) -> int:
        table = _table_ident(index)
        async with self._engine().begin() as conn:
            result = await conn.execute(
                text(f'DELETE FROM "{table}" WHERE data_source_id = :source'),
                {"source": data_source_id},
            )
            return int(result.rowcount)

    async def delete_document(self, index: str, doc_id: str) -> bool:
        table = _table_ident(index)
        if not await self._table_exists(table):
            return False
        async with self._engine().begin() as conn:
            await conn.execute(text(f'DELETE FROM "{table}" WHERE id = :id'), {"id": doc_id})
        return True

    async def create_index(self, *args: Any, **kwargs: Any) -> bool:
        return True  # 表按需自动创建

    async def index_exists(self, index: str) -> bool:
        return await self._table_exists(_table_ident(index))

    async def delete_index(self, index: str) -> bool:
        table = _table_ident(index)
        async with self._engine().begin() as conn:
            await conn.execute(text(f'DROP TABLE IF EXISTS "{table}"'))
        self._ready_tables.discard(table)
        self._columns.pop(table, None)
        return True

    async def close(self) -> None:
        return None
