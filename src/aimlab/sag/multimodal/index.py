"""Publication-aware image indexing, verification, reuse and cosine search."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator
from dataclasses import replace as narrow_scope
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    LanceDBVectorConfig,
    OceanBaseVectorConfig,
    ParadeDBVectorConfig,
    PgVectorConfig,
    RemoteVectorConfig,
    VectorConfig,
)
from aimlab.sag.core.storage.index_schemas import cosine_vector

from .types import (
    AssetKey,
    ImageIndexDimensionMismatch,
    ImageIndexInputError,
    ImageIndexSchemaMismatch,
    ImageIndexStorageError,
    ImageScope,
    ImageStore,
    Publication,
    Row,
    publication_query,
    valid_image_vector,
)

if TYPE_CHECKING:
    import pyarrow as pa

_log = logging.getLogger(__name__)
_REUSE_FIELDS = ("assets_dir", "image_path", "image_url", "vector", "input_fingerprint")
_HINT_FIELDS = ("id", "heading", "caption", "assets_dir", "image_path", "input_fingerprint")


class ImageIndex:
    """A single image index, independent of the text and graph index lifecycle.

    Operations are synchronous. Use a worker thread in async code. Open a new index
    for a different generation or a fresh view of concurrently committed data.
    """

    def __init__(self, store: ImageStore):
        self.store = store

    @classmethod
    def open(cls, config: VectorConfig, *, generation: str | None = None) -> ImageIndex:
        """Use the supplied store. A server generation is a physical database or index prefix."""
        if isinstance(config, ElasticsearchVectorConfig):
            from .elasticsearch import ESImageStore

            return cls(ESImageStore(config, generation))
        if isinstance(config, OceanBaseVectorConfig):
            from .oceanbase import OceanBaseImageStore

            return cls(OceanBaseImageStore(config.connection, generation))
        if isinstance(config, RemoteVectorConfig):
            from .remote_store import RemoteImageStore

            return cls(RemoteImageStore(config, generation))
        if isinstance(config, (PgVectorConfig, ParadeDBVectorConfig)):
            from ._remote import check_generation
            from .postgres import PgImageStore

            check_generation(generation)
            connection = config.connection
            if generation:
                connection = connection.model_copy(update={"database": generation})
            return cls(PgImageStore(connection, provider=config.provider))
        if isinstance(config, LanceDBVectorConfig) and config.path and generation is None:
            from .lance import LanceImageStore

            return cls(LanceImageStore(config.path))
        raise ImageIndexInputError("Expected a LanceDB directory or a supported server image index")

    def generation_names(self) -> list[str]:
        """List only the server generations belonging to this base destination."""
        from .elasticsearch import ESImageStore
        from .oceanbase import OceanBaseImageStore
        from .postgres import PgImageStore
        from .remote_store import RemoteImageStore

        if isinstance(self.store, (ESImageStore, OceanBaseImageStore, RemoteImageStore)):
            return self.store.generation_names()
        if isinstance(self.store, PgImageStore):
            return self.store.generation_databases()
        raise ImageIndexInputError("Local generations are owned by the caller")

    def database_exists(self, name: str) -> bool:
        """Check a generation database from its base connection without opening or creating it."""
        from .oceanbase import OceanBaseImageStore
        from .postgres import PgImageStore

        if isinstance(self.store, (OceanBaseImageStore, PgImageStore)):
            return self.store.database_exists(name)
        raise ImageIndexInputError("A generation database requires a SQL image index")

    def register_generation(self, name: str) -> bool:
        """Record a PostgreSQL generation for cleanup, returning False if it is absent."""
        from ._remote import check_generation
        from .postgres import PgImageStore

        if not isinstance(self.store, PgImageStore):
            raise ImageIndexInputError("Only PostgreSQL requires explicit generation registration")
        check_generation(name)
        return self.store.register_generation(name)

    @staticmethod
    def lance_table_schema(dimensions: int) -> pa.Schema:
        """Describe the Arrow layout used by existing local image tables."""
        from .lance import image_table_schema

        return image_table_schema(dimensions)

    @staticmethod
    def lance_table_dimensions(schema: pa.Schema) -> int:
        """Validate a local Arrow schema, accepting the pre-fingerprint layout."""
        from .lance import image_table_dimensions

        return image_table_dimensions(schema)

    @staticmethod
    def connect_lance(path: str | Path) -> Any:
        """Open or create the local database for legacy table maintenance."""
        from .lance import LanceImageStore

        return LanceImageStore(path).connect()

    @staticmethod
    def open_lance_table(path: str | Path) -> Any | None:
        """Return an existing local image table without creating an empty catalog."""
        from .lance import LanceImageStore

        return LanceImageStore(path).open_table()

    def migrate_lance(self, path: str | Path) -> int:
        """Copy an existing LanceDB image table to PostgreSQL once, without embedding."""
        from .lance import LanceImageStore
        from .postgres import PgImageStore

        if not isinstance(self.store, PgImageStore):
            raise ImageIndexInputError("The image migration destination must be PostgreSQL")
        return self.store.import_legacy(LanceImageStore(path))

    def dimensions(self, *, strict: bool = False) -> int | None:
        return self.store.dimensions(strict=strict)

    def check_dimensions(self, expected: int, *, strict: bool = True) -> int | None:
        actual = self.dimensions(strict=strict)
        if actual is not None and actual != expected:
            raise ImageIndexDimensionMismatch(
                "图片索引维度不匹配，请使用全部向量重建", actual, expected
            )
        return actual

    def rows(self, scope: ImageScope, *, columns: tuple[str, ...] | None = None) -> Iterator[Row]:
        """Stream rows for a snapshot or export, optionally omitting the vectors."""
        return self.store.rows(scope, columns=columns)

    def _reusable_rows(
        self,
        scope: ImageScope,
        dimensions: int,
        *,
        vectors: dict[AssetKey, list[float]] | None = None,
    ) -> tuple[dict[AssetKey, tuple[str, str]], int]:
        if self.check_dimensions(dimensions, strict=False) is None:
            return {}, 0
        current: dict[AssetKey, tuple[str, str]] = {}
        total = 0
        seen: set[AssetKey] = set()
        for row in self.rows(scope, columns=_REUSE_FIELDS):
            total += 1
            key = row["assets_dir"], row["image_path"]
            if key in seen:
                # Never select between ambiguous assets, even when one vector is invalid.
                current.pop(key, None)
                if vectors is not None:
                    vectors.pop(key, None)
                continue
            seen.add(key)
            fingerprint = row.get("input_fingerprint")
            if (
                all(key)
                and row["image_url"]
                and fingerprint
                and fingerprint.strip()
                and valid_image_vector(row["vector"], dimensions)
            ):
                current[key] = fingerprint, row["image_url"]
                if vectors is not None:
                    vectors[key] = row["vector"]
        return current, total

    def reusable_fingerprints(
        self,
        publication: Publication,
        dimensions: int,
        *,
        expected_urls: dict[AssetKey, str] | None = None,
    ) -> dict[AssetKey, str]:
        current, _ = self._reusable_rows(ImageScope(publication=publication), dimensions)
        return {
            key: fingerprint
            for key, (fingerprint, url) in current.items()
            if expected_urls is None or expected_urls.get(key) == url
        }

    def exportable_vectors(
        self,
        publication: Publication,
        dimensions: int,
        fingerprints: dict[AssetKey, str],
        urls: dict[AssetKey, str],
    ) -> dict[AssetKey, list[float]]:
        vectors: dict[AssetKey, list[float]] = {}
        current, _ = self._reusable_rows(
            ImageScope(publication=publication), dimensions, vectors=vectors
        )
        return {
            key: vectors[key]
            for key, digest in fingerprints.items()
            if current.get(key) == (digest, urls[key])
        }

    def merge(
        self,
        publication: Publication,
        dimensions: int,
        rows: list[Row],
        *,
        replace: bool = False,
        keep: dict[AssetKey, str] | None = None,
    ) -> None:
        """Update assets by (assets_dir, image_path) within a publication.

        The URL prefix, fingerprint and vector may change on retry. A patch keeps
        every asset outside the submitted pairs. A replacement keeps only the
        submitted pairs and any explicitly retained assets.
        """
        if not rows and not replace:
            return
        source, document, revision = publication
        scope = ImageScope(publication=publication)
        keep_urls: tuple[str, ...] = ()
        if replace and keep:
            current, total = self._reusable_rows(scope, dimensions)
            if any(key not in current or current[key][0] != digest for key, digest in keep.items()):
                raise ImageIndexStorageError("待保留的图片向量已变化")
            if not rows and total == len(keep):
                return
            keep_urls = tuple(current[key][1] for key in keep)
        keys = set(keep or {})
        normalized = []
        for row in rows:
            key = row.get("assets_dir", ""), row.get("image_path", "")
            if (
                not all(key)
                or key in keys
                or row.get("source_id") != source
                or row.get("document_id") != document
                or not row.get("image_url")
                or row["image_url"].partition("?")[2] != publication_query(revision)
            ):
                raise ImageIndexInputError("图片索引记录重复或与当前文档不匹配")
            keys.add(key)
            vector = cosine_vector(row.get("vector"), dimensions)
            if vector is None:
                raise ImageIndexInputError("图片向量无效")
            normalized.append({**row, "vector": vector.tolist()})
        if replace and keep:
            from .postgres import PgImageStore
            from .remote_store import RemoteImageStore

            # Two assets may have the same presentation URL in one publication.
            if isinstance(self.store, RemoteImageStore) or (
                isinstance(self.store, PgImageStore) and self.store.provider == "paradedb"
            ):
                self.store.merge(
                    scope,
                    dimensions,
                    normalized,
                    replace=True,
                    keep_urls=(),
                    keep_assets=tuple(keep),
                )
                return
        self.store.merge(scope, dimensions, normalized, replace=replace, keep_urls=keep_urls)

    def verify(
        self,
        publication: Publication,
        dimensions: int | None,
        expected: dict[AssetKey, str],
        *,
        expected_urls: dict[AssetKey, str] | None = None,
        batch: bool = False,
    ) -> bool:
        """Return whether stale rows remain. Batch verification reads only exact key pairs."""
        scope = ImageScope(publication=publication, assets=tuple(expected) if batch else None)
        try:
            if not expected:
                return not batch and bool(list(self.store.rows(scope, columns=("id",), limit=1)))
            if dimensions is None:
                raise ImageIndexDimensionMismatch("无法确认图片向量维度")
            current, total = self._reusable_rows(scope, dimensions)
        except (ImageIndexSchemaMismatch, TimeoutError, ConnectionError):
            raise
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            if getattr(error, "retryable", False):
                raise
            raise ImageIndexStorageError("图片向量索引读取失败") from None
        for key, digest in expected.items():
            if (
                key not in current
                or current[key][0] != digest
                or (expected_urls is not None and current[key][1] != expected_urls.get(key))
            ):
                raise ImageIndexStorageError("图片向量索引回读校验失败")
        return total > len(expected)

    def delete_obsolete(self, publication: Publication, obsolete: dict[AssetKey, str]) -> None:
        """Remove only assets whose old fingerprint still matches after an incomplete scan."""
        if obsolete:
            self.store.delete(ImageScope(publication=publication), obsolete=obsolete)

    def delete_stale(self, publication: Publication, keep: dict[AssetKey, str]) -> None:
        if self.dimensions() is None:
            raise ImageIndexStorageError("图片向量索引已变化")
        self.store.delete(ImageScope(publication=publication), keep=tuple(keep))

    def delete_documents(self, ids: list[str]) -> None:
        documents = tuple(dict.fromkeys(doc for doc in ids if doc))
        if documents:
            self.store.delete(ImageScope(document_ids=documents))

    def delete_source(self, source_id: str) -> None:
        if source_id:
            self.store.delete(ImageScope(source_ids=(source_id,)))

    def search(
        self,
        vector: list[float],
        *,
        scope: ImageScope | None = None,
        top_k: int = 3,
        fingerprint_match: Callable[[Row], bool] | None = None,
        max_scan: int = 4096,
    ) -> list[Row]:
        """Rank visible assets. Optionally recover an exact upload missed by joint encoding."""
        if top_k < 1:
            return []
        scope = scope or ImageScope()
        if not valid_image_vector(vector, None):
            raise ImageIndexInputError("图片查询向量无效")
        rows = self.store.nearest(scope, vector, top_k)
        if fingerprint_match and scope.publications_by_source and len(rows) == top_k:
            try:
                extra = self._recover_upload(scope, rows, vector, fingerprint_match, max_scan)
            except Exception as error:
                # An unavailable attachment must not discard valid vector results.
                _log.debug("Skipping image fingerprint recall (%s)", type(error).__name__)
            else:
                if extra:
                    rows = rows[: -len(extra)] + [
                        {**r, "recall_origin": "fingerprint"} for r in extra
                    ]
        hits = []
        for row in rows:
            try:
                distance = float(row["_distance"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(distance):
                score = round(max(0.0, min(1.0, 1.0 - distance)), 4)
                hits.append({**row, "score": score})
        return hits

    def _recover_upload(
        self,
        scope: ImageScope,
        rows: list[Row],
        vector: list[float],
        matches: Callable[[Row], bool],
        max_scan: int,
    ) -> list[Row]:
        if any(matches(row) for row in rows):
            return []
        candidates = list(self.store.rows(scope, columns=_HINT_FIELDS, limit=max_scan + 1))
        if len(candidates) > max_scan:
            return []
        # A display ID can be missing or shared by several assets. The asset
        # pair is required on write, but can repeat in another visible source.
        assets = {(r["assets_dir"], r["image_path"]) for r in candidates if matches(r)}
        if not assets:
            return []
        narrower = narrow_scope(scope, assets=tuple(sorted(assets)))
        limit = min(len(rows), 2)
        collisions = sum((r["assets_dir"], r["image_path"]) in assets for r in candidates) - len(
            assets
        )
        ranked = self.store.nearest(narrower, vector, limit + collisions)
        return [r for r in ranked if matches(r)][:limit]
