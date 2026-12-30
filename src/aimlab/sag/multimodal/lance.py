"""Local image vectors, compatible with the original document_images LanceDB table."""

from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import lancedb
import pyarrow as pa
from filelock import FileLock

from .types import (
    IMAGE_BATCH_SIZE,
    IMAGE_DELETE_BATCH_SIZE,
    IMAGE_FIELDS,
    IMAGE_TABLE_NAME,
    AssetKey,
    ImageIndexDimensionMismatch,
    ImageIndexInputError,
    ImageIndexSchemaMismatch,
    ImageScope,
    Row,
    publication_query,
    valid_image_vector,
)

_FINGERPRINT = "input_fingerprint"
# Existing tables store the publication in the URL. Merge on the physical columns
# and remove superseded URLs within the same logical asset scope in that commit.
_MERGE_KEYS = ["source_id", "document_id", "assets_dir", "image_path", "image_url"]
_PUBLICATION = "split_part(image_url, '?', 2)"


def image_table_schema(dimensions: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("source_id", pa.string()),
            pa.field("document_id", pa.string()),
            pa.field("assets_dir", pa.string()),
            pa.field("image_path", pa.string()),
            pa.field("image_url", pa.string()),
            pa.field("caption", pa.string()),
            pa.field("heading", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dimensions)),
            pa.field(_FINGERPRINT, pa.string()),
        ]
    )


def image_table_dimensions(schema: pa.Schema) -> int:
    """Distinguish a different embedding width from an unrecognizable index."""
    vector = schema.field("vector").type if schema.get_field_index("vector") >= 0 else None
    width = getattr(vector, "list_size", None)
    if width is None or width <= 0:
        raise ImageIndexSchemaMismatch("无法确认图片索引结构")
    for field in image_table_schema(width):
        if field.name == _FINGERPRINT and field.name not in schema.names:
            continue
        if schema.get_field_index(field.name) < 0 or schema.field(field.name).type != field.type:
            raise ImageIndexSchemaMismatch("图片索引结构不兼容")
    return width


def _check_width(table: Any, dimensions: int) -> None:
    actual = image_table_dimensions(table.schema)
    if actual != dimensions:
        raise ImageIndexDimensionMismatch(
            "图片索引维度不匹配，请使用全部向量重建", actual, dimensions
        )


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _in(field: str, values: Iterable[str]) -> str:
    items = ", ".join(_literal(value) for value in values)
    return f"{field} IN ({items})" if items else "false"


def _assets(keys: Iterable[AssetKey]) -> str:
    """Match exact directory/path pairs, even when file names repeat across directories."""
    paths: dict[str, list[str]] = {}
    for directory, path in keys:
        paths.setdefault(directory, []).append(path)
    terms = [
        f"(assets_dir = {_literal(directory)} AND {_in('image_path', names)})"
        for directory, names in paths.items()
    ]
    return "(" + " OR ".join(terms) + ")" if terms else "false"


def _where(scope: ImageScope) -> str:
    clauses = []
    for field, values in (
        ("source_id", scope.source_ids),
        ("document_id", scope.document_ids),
        ("id", scope.row_ids),
    ):
        if values is not None:
            clauses.append(_in(field, (value for value in values if value)))
    if scope.publication is not None:
        source, document, publication = scope.publication
        clauses.extend(
            (
                f"source_id = {_literal(source)}",
                f"document_id = {_literal(document)}",
                f"{_PUBLICATION} = {_literal(publication_query(publication))}",
            )
        )
    if scope.publications_by_source is not None:
        # Parked and published versions share the same table. Keep each allowlist tied
        # to its source and apply it before ranking.
        allowed = []
        for source, publications in scope.publications_by_source.items():
            if not source:
                continue
            queries = (publication_query(p) for p in publications if p)
            allowed.append(f"(source_id = {_literal(source)} AND {_in(_PUBLICATION, queries)})")
        clauses.append("(" + " OR ".join(allowed) + ")" if allowed else "false")
    if scope.assets is not None:
        clauses.append(_assets(scope.assets))
    return " AND ".join(clauses) or "true"


def _table_exists(db: Any) -> bool:
    if hasattr(db, "table_exists"):
        return db.table_exists([IMAGE_TABLE_NAME])
    names = db.list_tables() if hasattr(db, "list_tables") else db.table_names()
    return IMAGE_TABLE_NAME in getattr(names, "tables", names)


def _arrow_batch(rows: list[Row], schema: pa.Schema) -> pa.Table:
    if sys.platform == "win32" and pa.default_memory_pool().backend_name == "mimalloc":
        # A short-lived Windows worker can crash handing mimalloc buffers to LanceDB.
        # Only this batch needs the system allocator.
        pool = pa.system_memory_pool()
        return pa.Table.from_arrays(
            [
                pa.array([row.get(field.name) for row in rows], type=field.type, memory_pool=pool)
                for field in schema
            ],
            schema=schema,
        )
    return pa.Table.from_pylist(rows, schema=schema)


def _remove_duplicates(table: Any, scope: ImageScope, assets: dict[AssetKey, str]) -> None:
    # A replay updates *all* copies left by older concurrent writers. Only after
    # that commit are they interchangeable. Never select between old vectors.
    predicate = f"{_where(scope)} AND {_assets(assets)}"
    rows = (
        table.search()
        .where(predicate)
        .select(["assets_dir", "image_path", "image_url"])
        .with_row_id(True)
    )
    seen: set[AssetKey] = set()
    duplicates = []
    for row in rows.to_list():
        key = row["assets_dir"], row["image_path"]
        if assets[key] != row["image_url"]:
            continue
        if key in seen:
            duplicates.append(str(row["_rowid"]))
        seen.add(key)
    if duplicates:
        table.delete(f"{predicate} AND _rowid IN ({', '.join(duplicates)})")


class LanceImageStore:
    """A synchronous adapter for one physical LanceDB directory."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def connect(self) -> Any:
        self.path.mkdir(parents=True, exist_ok=True)
        return lancedb.connect(str(self.path))

    def open_table(self) -> Any | None:
        # Connecting to an empty directory creates __manifest in LanceDB 0.34.
        # Newer releases can omit that catalog even for valid tables.
        dataset = self.path / f"{IMAGE_TABLE_NAME}.lance"
        if not (dataset / "_versions").is_dir():
            return None
        db = self.connect()
        return db.open_table(IMAGE_TABLE_NAME) if _table_exists(db) else None

    def dimensions(self, *, strict: bool = False) -> int | None:
        table = self.open_table()
        if table is None:
            if strict and (self.path / f"{IMAGE_TABLE_NAME}.lance").exists():
                raise ImageIndexSchemaMismatch("无法打开图片索引")
            return None
        return image_table_dimensions(table.schema)

    def _write_lock(self) -> FileLock:
        self.path.mkdir(parents=True, exist_ok=True)
        return FileLock(self.path / f".{IMAGE_TABLE_NAME}.lock", timeout=30)

    def writable_table(self, schema: pa.Schema) -> Any:
        with self._write_lock():
            return self._open_or_create(schema)

    def _open_or_create(self, schema: pa.Schema) -> Any:
        """Open the latest table under the write lock, upgrading legacy columns if needed."""
        db = self.connect()
        if not _table_exists(db):
            return db.create_table(IMAGE_TABLE_NAME, schema=schema)
        table = db.open_table(IMAGE_TABLE_NAME)
        _check_width(table, schema.field("vector").type.list_size)
        if _FINGERPRINT not in table.schema.names:
            table.add_columns(schema.field(_FINGERPRINT))
        return table

    def rows(
        self,
        scope: ImageScope,
        *,
        columns: tuple[str, ...] | None = None,
        limit: int | None = None,
    ) -> Iterator[Row]:
        selected = columns if columns is not None else (*IMAGE_FIELDS, "vector")
        if not selected or not set(selected).issubset((*IMAGE_FIELDS, "vector")):
            raise ImageIndexInputError("Unknown image index projection")
        if limit is not None and limit <= 0:
            return
        table = self.open_table()
        if table is None:
            return
        query = table.search().where(_where(scope))
        if limit is not None:
            query = query.limit(limit)
        # Older schemas lack fingerprints. Read only an ID when that is the sole
        # requested field, so the result still contains one null per matching row.
        legacy = _FINGERPRINT not in table.schema.names
        fields = [field for field in selected if not (legacy and field == _FINGERPRINT)]
        query = query.select(fields or ["id"])
        for batch in query.to_batches(batch_size=IMAGE_BATCH_SIZE):
            for row in batch.to_pylist():
                yield {name: row.get(name) for name in selected}

    def nearest(self, scope: ImageScope, vector: list[float], limit: int) -> list[Row]:
        if limit <= 0:
            return []
        table = self.open_table()
        if table is None:
            return []
        _check_width(table, len(vector))
        fields = [field for field in IMAGE_FIELDS if field in table.schema.names]
        query = table.search(vector, vector_column_name="vector").metric("cosine")
        rows = (
            query.where(_where(scope), prefilter=True)
            .select([*fields, "_distance"])
            .limit(limit)
            .to_list()
        )
        for row in rows:
            row.setdefault(_FINGERPRINT, None)
        return rows

    def merge(
        self,
        scope: ImageScope,
        dimensions: int,
        rows: list[Row],
        *,
        replace: bool,
        keep_urls: tuple[str, ...],
    ) -> None:
        predicate = _where(scope.merge_scope(rows, full=replace))
        if keep_urls:
            predicate += f" AND NOT ({_in('image_url', keep_urls)})"
        if not rows:
            if replace and self.path.is_dir():
                with self._write_lock():
                    if (table := self.open_table()) is not None:
                        _check_width(table, dimensions)
                        table.delete(predicate)
            return
        assets = {(row["assets_dir"], row["image_path"]): row["image_url"] for row in rows}
        if len(assets) != len(rows):
            raise ImageIndexInputError("图片索引记录重复")
        schema = image_table_schema(dimensions)
        data = _arrow_batch(rows, schema)
        # Converting to float32 can overflow or underflow a previously valid vector.
        if not all(valid_image_vector(vector.as_py(), dimensions) for vector in data["vector"]):
            raise ImageIndexInputError("图片向量无效")
        # Two merges can both insert a missing asset when they start at the same
        # Lance version. Hold the schema lock from opening the table through commit.
        with self._write_lock():
            table = self._open_or_create(schema)
            merge = (
                table.merge_insert(_MERGE_KEYS)
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .when_not_matched_by_source_delete(predicate)
            )
            result = merge.execute(data)
            if result.num_inserted_rows + result.num_updated_rows > len(rows):
                _remove_duplicates(table, scope, assets)

    def delete(
        self,
        scope: ImageScope,
        *,
        obsolete: dict[AssetKey, str] | None = None,
        keep: tuple[AssetKey, ...] | None = None,
    ) -> None:
        if scope == ImageScope():
            raise ImageIndexInputError("An image deletion requires an explicit scope")
        if not self.path.is_dir():
            return
        extra = ""
        if obsolete is not None:
            if not obsolete:
                return
            matches = " OR ".join(
                f"(assets_dir = {_literal(directory)} AND image_path = {_literal(path)} "
                f"AND {_FINGERPRINT} = {_literal(fingerprint)})"
                for (directory, path), fingerprint in obsolete.items()
            )
            extra += f" AND ({matches})"
        if keep:
            extra += f" AND (assets_dir IS NULL OR image_path IS NULL OR NOT {_assets(keep)})"
        with self._write_lock():
            table = self.open_table()
            if table is None or (obsolete is not None and _FINGERPRINT not in table.schema.names):
                return
            if scope.document_ids is None:
                table.delete(_where(scope) + extra)
                return
            # Limit each Lance predicate without reopening the same table for every batch.
            ids = scope.document_ids
            for start in range(0, len(ids), IMAGE_DELETE_BATCH_SIZE):
                batch = replace(scope, document_ids=ids[start : start + IMAGE_DELETE_BATCH_SIZE])
                table.delete(_where(batch) + extra)
