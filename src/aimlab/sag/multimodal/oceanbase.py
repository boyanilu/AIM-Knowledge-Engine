"""OceanBase (MySQL mode) image storage with transactional publication replacement."""

from __future__ import annotations

import json
import re
from array import array
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

from aimlab.sag.config import OceanBaseConnectionConfig
from aimlab.sag.core.storage.oceanbase_projection import (
    VECTOR_TABLE_OPTIONS,
    decode_vector,
    needs_split,
    select_columns,
)
from aimlab.sag.exceptions import DatabaseError

from ._remote import KEY_FIELDS, check_generation, digest, document, filters, projection
from .types import (
    IMAGE_FIELDS,
    AssetKey,
    ImageIndexDimensionMismatch,
    ImageIndexInputError,
    ImageIndexSchemaMismatch,
    ImageScope,
    Row,
)

_KEYS = ("identity_key", *KEY_FIELDS)
_COLUMNS = (*_KEYS, *IMAGE_FIELDS, "vector")


def _where(terms: Iterable[tuple[str, list[str], bool]]) -> tuple[str, list[str]]:
    clauses, args = [], []
    for field, values, negate in terms:
        if not values:
            if not negate:
                return " WHERE 1 = 0", []
            continue
        op = "NOT IN" if negate else "IN"
        clauses.append(f"`{field}` {op} ({','.join(['%s'] * len(values))})")
        args.extend(values)
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), args


def _dimension(cursor: Any) -> int | None:
    cursor.execute(
        "SELECT column_name, lower(column_type), column_key FROM information_schema.columns "
        "WHERE table_schema=DATABASE() AND table_name='document_images'"
    )
    columns = {name: (kind, key) for name, kind, key in cursor}
    if not columns:
        return None
    vector = re.fullmatch(r"vector\(([1-9][0-9]*)\)", columns.get("vector", ("",))[0])
    if (
        not vector
        or any(columns.get(field, ("",))[0] != "longtext" for field in IMAGE_FIELDS)
        or any(columns.get(field, ("",))[0] != "char(64)" for field in _KEYS)
        or columns["identity_key"][1] != "PRI"
    ):
        raise ImageIndexSchemaMismatch("OceanBase 图片索引结构不兼容")
    return int(vector.group(1))


def _create(cursor: Any, width: int, owner: str) -> None:
    if type(width) is not int or width < 1:
        raise ImageIndexInputError("图片向量维度无效")
    keys = ", ".join(f"`{key}` CHAR(64) NOT NULL" for key in _KEYS)
    metadata = ", ".join(f"`{field}` LONGTEXT" for field in IMAGE_FIELDS)
    cursor.execute(
        f"CREATE TABLE IF NOT EXISTS document_images ({keys}, {metadata}, "
        f"`vector` VECTOR({width}) NOT NULL, PRIMARY KEY(identity_key), "
        "KEY ix_img_source(source_key), KEY ix_img_document(document_key), "
        f"KEY ix_img_pub(publication_key)) CHARSET=utf8mb4 COLLATE=utf8mb4_bin {VECTOR_TABLE_OPTIONS} COMMENT=%s",
        (owner,),
    )


def _insert(cursor: Any, rows: list[Row]) -> None:
    fields = ", ".join(f"`{field}`" for field in _COLUMNS)
    markers = ", ".join(["%s"] * len(_COLUMNS))
    updates = ", ".join(
        f"`{field}`=VALUES(`{field}`)" for field in _COLUMNS if field != "identity_key"
    )
    values = []
    for raw in rows:
        row = document(raw)
        row["vector"] = json.dumps(row["vector"], allow_nan=False, separators=(",", ":"))
        values.append(tuple(row[field] for field in _COLUMNS))
    cursor.execute("SELECT OB_VERSION()")
    if needs_split(str(cursor.fetchone()[0])):
        # These rows contain every column and have just one key. Older releases
        # reject VALUES(vector) in an ON DUPLICATE KEY UPDATE expression.
        cursor.executemany(f"REPLACE INTO document_images ({fields}) VALUES ({markers})", values)
        return
    cursor.executemany(
        f"INSERT INTO document_images ({fields}) VALUES ({markers}) ON DUPLICATE KEY UPDATE {updates}",
        values,
    )


class OceanBaseImageStore:
    def __init__(self, base: OceanBaseConnectionConfig, generation: str | None = None):
        check_generation(generation)
        self.config = base.model_copy(update={"database": generation}) if generation else base
        # Track only tables created for this base, including interrupted rebuilds.
        # Dropping/recreating a database cannot confer ownership by name alone.
        self.owner = "aimlab-image-base-" + digest(base.database)

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        import pymysql

        from aimlab.sag.core.storage.runtime import mysql_connect

        try:
            with mysql_connect(self.config) as conn, conn.cursor() as cursor:
                yield cursor
                conn.commit()
        except pymysql.MySQLError as exc:
            code = exc.args[0] if exc.args else None
            raise DatabaseError(
                "OceanBase image index operation failed",
                provider="oceanbase",
                retryable=code in {1040, 1205, 1213, 2002, 2003, 2006, 2013},
            ) from None

    def dimensions(self, *, strict: bool = False) -> int | None:
        with self._transaction() as cursor:
            width = _dimension(cursor)
            if strict:
                # information_schema may hide a table the caller cannot read.
                # Only a real missing-table error is safe to treat as absent.
                import pymysql

                try:
                    cursor.execute("SELECT * FROM document_images LIMIT 0")
                except pymysql.MySQLError as error:
                    if width is not None or error.args[:1] != (1146,):
                        raise
                else:
                    if width is None:
                        raise ImageIndexSchemaMismatch("OceanBase 图片索引结构不兼容")
            return width

    def database_exists(self, name: str) -> bool:
        with self._transaction() as cursor:
            cursor.execute(
                "SELECT 1 FROM information_schema.schemata WHERE schema_name=%s", (name,)
            )
            return cursor.fetchone() is not None

    def generation_names(self) -> list[str]:
        with self._transaction() as cursor:
            cursor.execute(
                "SELECT table_schema FROM information_schema.tables WHERE table_name='document_images' "
                "AND table_comment=%s AND table_schema<>DATABASE() ORDER BY table_schema",
                (self.owner,),
            )
            return [row[0] for row in cursor]

    def rows(
        self, scope: ImageScope, *, columns: tuple[str, ...] | None = None, limit: int | None = None
    ) -> Iterator[Row]:
        import pymysql

        selected = projection(columns)
        where, args = _where(filters(scope))
        with self._transaction() as cursor:
            if (limit is not None and limit <= 0) or (width := _dimension(cursor)) is None:
                return
            split_width = None
            if "vector" in selected:
                cursor.execute("SELECT OB_VERSION()")
                if needs_split(str(cursor.fetchone()[0])):
                    split_width = width
            fields = select_columns(selected, ("vector",), split_width)
            with cursor.connection.cursor(pymysql.cursors.SSCursor) as stream:
                sql = f"SELECT {fields} FROM document_images{where}"
                if limit is not None:
                    stream.execute(sql + " LIMIT %s", [*args, limit])
                else:
                    stream.execute(sql, args)
                names = [column[0] for column in stream.description]
                for values in stream:
                    row = dict(zip(names, values, strict=True))
                    if "vector" in row:
                        decode_vector(row, "vector")
                        row["vector"] = array("f", row["vector"]).tolist()
                    yield row

    def nearest(self, scope: ImageScope, vector: list[float], limit: int) -> list[Row]:
        where, args = _where(filters(scope))
        fields = ", ".join(f"`{field}`" for field in IMAGE_FIELDS)
        with self._transaction() as cursor:
            width = _dimension(cursor)
            if width is None or limit <= 0:
                return []
            if width != len(vector):
                raise ImageIndexDimensionMismatch("图片查询向量维度不匹配", width, len(vector))
            cursor.execute(
                f"SELECT {fields}, cosine_distance(`vector`, %s) AS _distance "
                f"FROM document_images{where} ORDER BY _distance, identity_key LIMIT %s",
                [json.dumps(vector, allow_nan=False), *args, limit],
            )
            return [dict(zip((*IMAGE_FIELDS, "_distance"), row, strict=True)) for row in cursor]

    def merge(
        self,
        scope: ImageScope,
        dimensions: int,
        rows: list[Row],
        *,
        replace: bool,
        keep_urls: tuple[str, ...],
    ) -> None:
        scope = scope.merge_scope(rows, full=replace)
        with self._transaction() as cursor:
            width = _dimension(cursor)
            if width is None:
                if not rows:
                    return
                _create(cursor, dimensions, self.owner)
                width = _dimension(cursor)
            if width != dimensions:
                raise ImageIndexDimensionMismatch("图片索引维度不匹配", width, dimensions)
            if replace or rows:
                where, args = _where(filters(scope, keep_urls=keep_urls))
                cursor.execute("DELETE FROM document_images" + where, args)
            if rows:
                _insert(cursor, rows)

    def delete(
        self,
        scope: ImageScope,
        *,
        obsolete: dict[AssetKey, str] | None = None,
        keep: tuple[AssetKey, ...] | None = None,
    ) -> None:
        if not any(filters(scope)):
            raise ImageIndexInputError("An image deletion requires an explicit scope")
        where, args = _where(filters(scope, obsolete=obsolete, keep=keep))
        with self._transaction() as cursor:
            if _dimension(cursor) is not None:
                cursor.execute("DELETE FROM document_images" + where, args)
