"""Synchronous pgvector image storage for use by worker threads.

The table is optional and belongs to the configured vector database. A successful
first creation (including a legacy import) commits atomically with its rows. Its
continued existence is the durable migration marker, even after the last deletion.
"""

from __future__ import annotations

import json
import math
from array import array
from collections.abc import Iterator
from contextlib import closing, contextmanager
from itertools import islice
from typing import Any, Literal
from uuid import uuid4

from aimlab.sag.config import PostgresConnectionConfig
from aimlab.sag.core.storage.pgvector_store import _HNSW_MAX_DIMENSIONS, _vec_literal
from aimlab.sag.exceptions import DatabaseError

from ._remote import identity_key
from .types import (
    IMAGE_BATCH_SIZE,
    AssetKey,
    ImageIndexDimensionMismatch,
    ImageIndexInputError,
    ImageIndexSchemaMismatch,
    ImageIndexStorageError,
    ImageScope,
    ImageStore,
    Row,
    publication_query,
    valid_image_vector,
)
from .types import (
    IMAGE_FIELDS as _FIELDS,
)


def _asset_predicate(keys: tuple[AssetKey, ...], args: list[Any]) -> str:
    args.extend([[directory for directory, _ in keys], [path for _, path in keys]])
    return "(assets_dir, image_path) IN (SELECT * FROM unnest(%s::text[], %s::text[]))"


def _filters(scope: ImageScope) -> tuple[list[str], list[Any]]:
    clauses: list[str] = []
    args: list[Any] = []
    for field, values in (
        ("source_id", scope.source_ids),
        ("document_id", scope.document_ids),
        ("id", scope.row_ids),
    ):
        if values is not None:
            clauses.append(f"{field} = ANY(%s::text[])")
            args.append([v for v in values if v])
    if scope.publication is not None:
        source, document, revision = scope.publication
        clauses.append("source_id = %s AND document_id = %s AND split_part(image_url, '?', 2) = %s")
        args.extend([source, document, publication_query(revision)])
    if scope.publications_by_source is not None:
        pairs = [
            (source, publication_query(revision))
            for source, revisions in scope.publications_by_source.items()
            for revision in revisions
            if source and revision
        ]
        clauses.append(
            "(source_id, split_part(image_url, '?', 2)) IN "
            "(SELECT * FROM unnest(%s::text[], %s::text[]))"
        )
        args.extend([[s for s, _ in pairs], [q for _, q in pairs]])
    if scope.assets is not None:
        clauses.append(_asset_predicate(scope.assets, args))
    return clauses, args


def _where(clauses: list[str]) -> str:
    return " WHERE " + " AND ".join(clauses) if clauses else ""


def _values(row: Row, width: int) -> tuple[Any, ...]:
    if not valid_image_vector(row.get("vector"), width):
        raise ImageIndexInputError("图片向量或资产标识无效")
    key = bytes.fromhex(identity_key(row))
    return (key, *(row.get(field) for field in _FIELDS), _vec_literal(row["vector"]))


def _insert(cursor: Any, rows: list[Row], width: int, *, importing: bool = False) -> None:
    from psycopg2.extras import execute_values

    update = (
        ""
        if importing
        else (
            " ON CONFLICT (asset_key) DO UPDATE SET id=excluded.id, image_url=excluded.image_url, "
            "caption=excluded.caption, "
            "heading=excluded.heading, input_fingerprint=excluded.input_fingerprint, vector=excluded.vector"
        )
    )
    execute_values(
        cursor,
        f"INSERT INTO document_images (asset_key, {', '.join(_FIELDS)}, vector) VALUES %s" + update,
        [_values(row, width) for row in rows],
        page_size=IMAGE_BATCH_SIZE,
    )


def _dimension(cursor: Any) -> int | None:
    cursor.execute(
        "SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid=to_regclass('document_images') AND attnum > 0 AND NOT attisdropped"
    )
    columns = dict(cursor.fetchall())
    if not columns:
        return None
    vector = columns.pop("vector", "")
    expected = dict.fromkeys(_FIELDS, "text")
    expected["asset_key"] = "bytea"
    if (
        not vector.startswith("vector(")
        or not vector.endswith(")")
        or not vector[7:-1].isdigit()
        or any(columns.get(field) != kind for field, kind in expected.items())
    ):
        raise ImageIndexSchemaMismatch("PostgreSQL 图片索引结构不兼容")
    return int(vector[7:-1])


def _lock_creation(cursor: Any) -> None:
    cursor.execute(
        "SELECT pg_advisory_xact_lock(hashtext(current_schema()), hashtext('document_images'))"
    )


@contextmanager
def _database_errors(provider: str) -> Iterator[None]:
    """Keep connection details and duplicate asset values out of API and job errors."""
    import psycopg2

    try:
        yield
    except psycopg2.Error as error:
        state = error.pgcode
        transient = (
            state.startswith(("08", "40", "53"))
            or state in {"55P03", "57014", "57P01", "57P02", "57P03"}
            if state
            else isinstance(error, (psycopg2.OperationalError, psycopg2.InterfaceError))
        )
        raise DatabaseError(
            "PostgreSQL image index operation failed",
            provider=provider,
            retryable=transient,
            details={"sqlstate": state},
        ) from None


def _create(cursor: Any, width: int) -> None:
    if type(width) is not int or width < 1:
        raise ImageIndexInputError("图片向量维度无效")
    cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cursor.execute(
        "CREATE TABLE document_images (asset_key bytea PRIMARY KEY, id text, "
        "source_id text NOT NULL, document_id text NOT NULL, assets_dir text NOT NULL, "
        "image_path text NOT NULL, image_url text NOT NULL, caption text, heading text, "
        f"input_fingerprint text, vector vector({width}) NOT NULL)"
    )
    cursor.execute("CREATE INDEX ON document_images (source_id, document_id)")
    cursor.execute("CREATE INDEX ON document_images (document_id)")
    if width <= _HNSW_MAX_DIMENSIONS:
        cursor.execute("CREATE INDEX ON document_images USING hnsw (vector vector_cosine_ops)")


class PgImageStore:
    """One pgvector generation. Each operation owns and closes its connection."""

    def __init__(
        self,
        connection: PostgresConnectionConfig,
        *,
        provider: Literal["pgvector", "paradedb"] = "pgvector",
    ):
        self.config = connection
        self.provider = provider

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        import psycopg2

        config = self.config
        options: dict[str, Any] = {}
        tls = config.tls
        if tls is not None:
            options["sslmode"] = tls.mode
            if tls.ca_file:
                options["sslrootcert"] = tls.ca_file
            if tls.client_cert_file:
                options.update(sslcert=tls.client_cert_file, sslkey=tls.client_key_file)
        with (
            _database_errors(self.provider),
            closing(
                psycopg2.connect(
                    host=config.host,
                    port=config.port,
                    user=config.user,
                    password=config.password,
                    dbname=config.database,
                    connect_timeout=math.ceil(config.connect_timeout),
                    options=f"-c statement_timeout={math.ceil(config.command_timeout * 1000)}",
                    **options,
                )
            ) as conn,
            conn,
            conn.cursor() as cursor,
        ):
            yield cursor

    def dimensions(self, *, strict: bool = False) -> int | None:
        with self._transaction() as cursor:
            return _dimension(cursor)

    def database_exists(self, name: str) -> bool:
        """Probe a candidate generation from the configured base database."""
        with self._transaction() as cursor:
            cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,))
            return cursor.fetchone() is not None

    def register_generation(self, name: str) -> bool:
        """Remember a private vector database for deletion after a failed retirement.

        Scope the registry to the owning base database. Check the catalog OID as
        well as the name so a replacement database cannot inherit an old entry.
        """
        with self._transaction() as cursor:
            _lock_creation(cursor)
            cursor.execute("SELECT oid FROM pg_database WHERE datname = %s", (name,))
            row = cursor.fetchone()
            if row is None:
                return False
            cursor.execute(
                "CREATE TABLE IF NOT EXISTS document_image_generations "
                "(database_name text PRIMARY KEY, database_oid oid NOT NULL)"
            )
            cursor.execute(
                "DELETE FROM document_image_generations g WHERE NOT EXISTS "
                "(SELECT 1 FROM pg_database d WHERE d.oid=g.database_oid AND d.datname=g.database_name)"
            )
            cursor.execute(
                "INSERT INTO document_image_generations VALUES (%s, %s) ON CONFLICT DO NOTHING",
                (name, row[0]),
            )
            return True

    def generation_databases(self) -> list[str]:
        """List only registered databases that still belong to this deployment."""
        with self._transaction() as cursor:
            cursor.execute("SELECT to_regclass('document_image_generations')")
            if cursor.fetchone()[0] is None:
                return []
            cursor.execute(
                "SELECT g.database_name FROM document_image_generations g JOIN pg_database d "
                "ON d.oid=g.database_oid AND d.datname=g.database_name ORDER BY g.database_name"
            )
            return [row[0] for row in cursor]

    def import_legacy(self, source: ImageStore) -> int:
        """Import one stable legacy snapshot, including parked and staged publications.

        Duplicate merge keys or invalid rows abort the entire transaction. The
        caller can repair the original file and retry without a partially copied index.
        """
        with self._transaction() as cursor:
            _lock_creation(cursor)
            if _dimension(cursor) is not None:
                return 0
            width = source.dimensions(strict=True)
            if width is None:
                return 0
            _create(cursor, width)
            copied = 0
            stream = source.rows(ImageScope())
            while batch := list(islice(stream, IMAGE_BATCH_SIZE)):
                _insert(cursor, batch, width, importing=True)
                copied += len(batch)
            cursor.execute("SELECT COUNT(*) FROM document_images")
            if cursor.fetchone()[0] != copied:
                raise ImageIndexStorageError("图片向量迁移校验失败")
            return copied

    def rows(
        self, scope: ImageScope, *, columns: tuple[str, ...] | None = None, limit: int | None = None
    ) -> Iterator[Row]:
        selected = columns if columns is not None else (*_FIELDS, "vector")
        if not selected or not set(selected).issubset((*_FIELDS, "vector")):
            raise ImageIndexInputError("Unknown image index projection")
        fields = ", ".join("vector::text" if col == "vector" else col for col in selected)
        clauses, args = _filters(scope)
        with self._transaction() as cursor:
            if _dimension(cursor) is None:
                return
            # Server-side cursors keep snapshot exports bounded even for large corpora.
            with cursor.connection.cursor(name=f"images_{uuid4().hex}") as stream:
                stream.itersize = IMAGE_BATCH_SIZE
                stream.execute(
                    f"SELECT {fields} FROM document_images" + _where(clauses) + " LIMIT %s",
                    [*args, limit],
                )
                for values in stream:
                    row = dict(zip(selected, values, strict=True))
                    if "vector" in row:
                        row["vector"] = array("f", json.loads(row["vector"])).tolist()
                    yield row

    def nearest(self, scope: ImageScope, vector: list[float], limit: int) -> list[Row]:
        clauses, args = _filters(scope)
        with self._transaction() as cursor:
            width = _dimension(cursor)
            if width is None or limit <= 0:
                return []
            if width != len(vector):
                raise ImageIndexDimensionMismatch("图片查询向量维度不匹配", width, len(vector))
            # A filtered HNSW plan can consume its candidate budget on excluded
            # publications. Make scoped ranking exact, even on older pgvector.
            order = "(_distance + 0), asset_key" if clauses else "_distance"
            fields = ", ".join(_FIELDS)
            cursor.execute(
                f"SELECT {fields}, _distance FROM (SELECT {fields}, asset_key, "
                "vector <=> %s::vector AS _distance FROM document_images"
                + _where(clauses)
                + f") visible ORDER BY {order} LIMIT %s",
                [_vec_literal(vector), *args, limit],
            )
            return [dict(zip((*_FIELDS, "_distance"), row, strict=True)) for row in cursor]

    def merge(
        self,
        scope: ImageScope,
        dimensions: int,
        rows: list[Row],
        *,
        replace: bool,
        keep_urls: tuple[str, ...],
        keep_assets: tuple[AssetKey, ...] = (),
    ) -> None:
        scope = scope.merge_scope(rows, full=replace)
        with self._transaction() as cursor:
            width = _dimension(cursor)
            if width is None:
                if not rows:
                    return
                _lock_creation(cursor)
                width = _dimension(cursor)
                if width is None:
                    _create(cursor, dimensions)
                    width = dimensions
            if width != dimensions:
                raise ImageIndexDimensionMismatch("图片索引维度不匹配", width, dimensions)
            # Also retire legacy URL-based keys for the exact assets in this patch.
            if replace or rows:
                clauses, args = _filters(scope)
                if keep_assets:
                    clauses.append("NOT " + _asset_predicate(keep_assets, args))
                elif keep_urls:
                    clauses.append("image_url <> ALL(%s::text[])")
                    args.append(list(keep_urls))
                cursor.execute("DELETE FROM document_images" + _where(clauses), args)
            if rows:
                _insert(cursor, rows, dimensions)

    def delete(
        self,
        scope: ImageScope,
        *,
        obsolete: dict[AssetKey, str] | None = None,
        keep: tuple[AssetKey, ...] | None = None,
    ) -> None:
        clauses, args = _filters(scope)
        if not clauses:
            raise ImageIndexInputError("An image deletion requires an explicit scope")
        if obsolete is not None:
            clauses.append(
                "(assets_dir, image_path, input_fingerprint) IN "
                "(SELECT * FROM unnest(%s::text[], %s::text[], %s::text[]))"
            )
            args.extend(
                [[a for a, _ in obsolete], [p for _, p in obsolete], list(obsolete.values())]
            )
        if keep:
            clauses.append("NOT " + _asset_predicate(keep, args))
        with self._transaction() as cursor:
            if _dimension(cursor) is not None:
                cursor.execute("DELETE FROM document_images" + _where(clauses), args)
