"""Read physical dimensions without provisioning an engine or a new vector index."""

from __future__ import annotations

import asyncio
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from aimlab.sag.exceptions import ConfigError, SagError, StorageError, StorageSchemaMismatchError

if TYPE_CHECKING:
    from aimlab.sag.config import EngineConfig


@dataclass(frozen=True)
class LanceDBInspection:
    """Verified widths and whether any inspected table contains rows."""

    dimensions: frozenset[int]
    populated: bool


def _lance_tables(root: Path, required: frozenset[str]) -> set[str]:
    # Merely connecting can create a directory or a new catalog in an empty location.
    from aimlab.sag.multimodal import IMAGE_TABLE_NAME

    try:
        tables = {entry.stem for entry in root.iterdir() if entry.suffix == ".lance"}
    except FileNotFoundError:
        return set()
    if not tables:
        return set()
    if tables - required - {IMAGE_TABLE_NAME}:
        raise StorageSchemaMismatchError("Unrecognized LanceDB namespace")
    if tables.intersection(required) and not required.issubset(tables):
        raise StorageSchemaMismatchError("Incomplete LanceDB vector tables")
    # LanceDB 0.34 creates a missing __manifest even for list_tables(). The 0.42
    # directory backend also supports valid namespaces with no catalog at all.
    import lancedb

    catalog = root / "__manifest"
    if catalog.exists() or tuple(map(int, lancedb.__version__.split(".")[:2])) < (0, 42):
        if not any((catalog / "_versions").glob("*.manifest")):
            raise StorageSchemaMismatchError("Missing or incomplete LanceDB catalog")
    return tables


def inspect_lancedb_indexes(
    path: str | Path,
    *,
    include_images: bool = True,
    storage_mode: str = "normal",
    max_dimensions: int | None = None,
) -> LanceDBInspection:
    """Inspect one existing local namespace without creating a database or repairing tables.

    Image-only namespaces are valid. All main tables must be present together.
    Call this synchronous function on a worker thread in asynchronous applications.
    """
    import lancedb

    from aimlab.sag.core.storage.index_schemas import MODE_INDEX_NAMES
    from aimlab.sag.core.storage.lancedb_store import LanceDBStore
    from aimlab.sag.multimodal import IMAGE_TABLE_NAME, ImageIndex

    root = Path(path)
    store = LanceDBStore(str(root), storage_mode=storage_mode)
    try:
        tables = _lance_tables(root, frozenset(MODE_INDEX_NAMES[storage_mode]))
        if not include_images:
            tables.discard(IMAGE_TABLE_NAME)
        if not tables:
            return LanceDBInspection(frozenset(), False)
        for name in tables:
            versions = root / f"{name}.lance" / "_versions"
            if not any(versions.glob("*.manifest")):
                raise StorageSchemaMismatchError(f"Incomplete LanceDB table {name}")
        db = lancedb.connect(str(root))
        widths: set[int] = set()
        populated = False
        for name in tables:
            table = db.open_table(name)
            if name == IMAGE_TABLE_NAME:
                width = ImageIndex.lance_table_dimensions(table.schema)
                if max_dimensions is not None and width > max_dimensions:
                    raise StorageSchemaMismatchError("Unsupported image vector width")
            else:
                width = store.validate_table_schema(
                    name, table.schema, max_dimensions=max_dimensions
                )
            widths.add(width)
            populated = populated or table.count_rows() > 0
        return LanceDBInspection(frozenset(widths), populated)
    except SagError:
        raise
    except Exception as exc:
        raise StorageError("Cannot inspect LanceDB indexes", provider="lancedb") from exc


def _closed_wal_version(path: Path) -> tuple[int, ...] | None:
    """Identify a checkpointed WAL file without opening a SQLite connection."""
    stat = path.stat()
    with path.open("rb") as stream:
        # The file header records the SQLite read and write versions at 18 and 19.
        if stream.read(20)[18:20] != b"\x02\x02":
            return None
    for suffix in ("-wal", "-shm", "-journal"):
        try:
            Path(f"{path}{suffix}").stat()
        except FileNotFoundError:
            continue
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def sqlite_has_content(data_dir: str | Path) -> bool:
    """Check the default SQLite database for published, legacy or staged content.

    Missing files are empty. Incomplete or unreadable schemas must never authorize
    switching to an empty index. Read-only mode still sees committed WAL rows.
    """
    from aimlab.sag.db.models import (
        Article,
        Entity,
        EventEntity,
        KBDocument,
        SourceChunk,
        SourceEvent,
    )

    path = Path(data_dir) / "sag.db"
    try:
        try:
            path.stat()
        except FileNotFoundError:
            return False
        path = path.resolve()
        # The Windows extended path prefix contains a '?' that must be encoded
        # as part of the filename, separately from SQLite's URI parameters.
        uri = "file:" + quote(str(path), safe="") if os.name == "nt" else path.as_uri()
        # Even mode=ro creates sidecars for a closed WAL database. Never ignore
        # an active WAL, and fail closed if a writer starts during the snapshot.
        closed = _closed_wal_version(path)
        options = "?mode=ro&immutable=1" if closed else "?mode=ro"
        with closing(sqlite3.connect(uri + options, uri=True)) as db:
            populated = any(
                db.execute(f'SELECT 1 FROM "{model.__tablename__}" LIMIT 1').fetchone()
                for model in (SourceChunk, SourceEvent, Entity, EventEntity, Article, KBDocument)
            )
        if closed and closed != _closed_wal_version(path):
            raise StorageError("SQLite changed during inspection", provider="sqlite")
        return populated
    except (OSError, sqlite3.Error) as exc:
        raise StorageError("Cannot inspect SQLite content", provider="sqlite") from exc


async def inspect_vector_dimensions(config: EngineConfig) -> frozenset[int]:
    """Return verified physical widths of existing text and graph indexes.

    No objects means an empty set. A partial layout, an unreadable store or a
    malformed column raises instead of reporting a missing or compatible store.
    Image widths are available separately through ImageIndex.dimensions().
    """
    from aimlab.sag.core.resources import build_storage
    from aimlab.sag.core.storage.index_schemas import MODE_INDEX_NAMES

    vector = config.vector
    if vector is None or vector.provider not in (
        "lancedb",
        "elasticsearch",
        "pgvector",
        "paradedb",
        "oceanbase",
        "milvus",
        "qdrant",
        "infinity",
    ):
        raise ConfigError("Vector dimension inspection is unavailable for this provider")
    if vector.provider == "lancedb":
        local = await asyncio.to_thread(
            inspect_lancedb_indexes,
            vector.path,
            include_images=False,
            storage_mode=config.storage_mode,
        )
        return local.dimensions

    required = frozenset(MODE_INDEX_NAMES[config.storage_mode])
    try:
        storage = build_storage(config)
        try:
            store = storage.vector
            present = required.intersection(await store.schema_object_names())
            if not present:
                return frozenset()
            if present != required:
                raise StorageSchemaMismatchError("Incomplete vector index schema")
            widths = set()
            for name in MODE_INDEX_NAMES[config.storage_mode]:
                width = await store.validate_schema_object(name, None)
                if type(width) is not int or width < 1:
                    raise StorageSchemaMismatchError(f"Cannot verify vector width of {name}")
                widths.add(width)
            return frozenset(widths)
        finally:
            await storage.aclose()
    except SagError:
        raise
    except Exception as exc:
        raise StorageError(
            "Cannot inspect vector index dimensions", provider=vector.provider
        ) from exc
