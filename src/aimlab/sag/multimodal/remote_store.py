"""Publication-aware image operations on the synchronous collection backends."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from typing import Literal

from aimlab.sag.config import RemoteVectorConfig
from aimlab.sag.core.adapters.models import Filter, VectorQuery, VectorRecord
from aimlab.sag.core.storage.remote_backend import RemoteBackend, make_backend, writer_lock
from aimlab.sag.exceptions import StorageSchemaMismatchError

from ._remote import document, filters, projection
from .types import (
    IMAGE_BATCH_SIZE,
    IMAGE_FIELDS,
    IMAGE_TABLE_NAME,
    AssetKey,
    ImageIndexDimensionMismatch,
    ImageIndexInputError,
    ImageIndexSchemaMismatch,
    ImageScope,
    Row,
)

_GENERATION = r"aim_vectors_[0-9a-f]{32}"


def _query(
    terms: Iterable[tuple[str, list[str], bool]],
) -> Filter | Literal[False] | None:
    """None denotes a full scan, False means an empty allowlist."""
    clauses = []
    for field, values, negate in terms:
        if not values:
            if not negate:
                return False
            continue
        clause = Filter.one_of(field, values)
        clauses.append(Filter.negate(clause) if negate else clause)
    return Filter.all(*clauses) if clauses else None


def _record(row: Row) -> VectorRecord:
    payload = document(row)
    vector = payload.pop("vector")
    # Display IDs can repeat in different publications, or be absent.
    return VectorRecord(payload["identity_key"], payload, {"vector": vector})


class RemoteImageStore:
    """Each operation owns its client, including while streaming an export."""

    def __init__(self, config: RemoteVectorConfig, generation: str | None = None):
        if generation is None:
            generation = config.generation
        if generation is not None and (
            not isinstance(generation, str)
            or not re.fullmatch(_GENERATION, generation)
            or config.generation not in (None, generation)
        ):
            raise ImageIndexInputError("Invalid image generation name")
        self.config = config.model_copy(update={"generation": generation})

    @contextmanager
    def _client(self) -> Iterator[RemoteBackend]:
        try:
            with closing(make_backend(self.config, language="zh")) as client:
                yield client
        except ImageIndexSchemaMismatch:
            raise
        except StorageSchemaMismatchError:
            raise ImageIndexSchemaMismatch("图片索引结构不兼容") from None

    def generation_names(self) -> list[str]:
        # Require the entire owned prefix, a canonical generation and the exact logical table.
        pattern = re.compile(
            rf"{re.escape(self.config.namespace)}_({_GENERATION})__{IMAGE_TABLE_NAME}"
        )
        with self._client() as client:
            return sorted(
                m[1] for name in client.collection_names() if (m := pattern.fullmatch(name))
            )

    def dimensions(self, *, strict: bool = False) -> int | None:
        with self._client() as client:
            return client.dimensions(IMAGE_TABLE_NAME)

    def rows(
        self, scope: ImageScope, *, columns: tuple[str, ...] | None = None, limit: int | None = None
    ) -> Iterator[Row]:
        selected = projection(columns)
        query = _query(filters(scope))
        if query is False or (limit is not None and limit <= 0):
            return
        with self._client() as client:
            if client.dimensions(IMAGE_TABLE_NAME) is None:
                return
            records = client.scan(
                IMAGE_TABLE_NAME,
                query,
                include_vectors="vector" in selected,
                batch_size=IMAGE_BATCH_SIZE,
            )
            for i, record in enumerate(records, 1):
                yield {
                    name: (record.vectors if name == "vector" else record.payload).get(name)
                    for name in selected
                }
                if limit is not None and i >= limit:
                    break

    def nearest(self, scope: ImageScope, vector: list[float], limit: int) -> list[Row]:
        query = _query(filters(scope))
        if query is False or limit <= 0:
            return []
        with self._client() as client:
            width = client.dimensions(IMAGE_TABLE_NAME)
            if width is None:
                return []
            if width != len(vector):
                raise ImageIndexDimensionMismatch("图片查询向量维度不匹配", width, len(vector))
            hits = client.search(
                IMAGE_TABLE_NAME, VectorQuery(vector=vector, limit=limit, filters=query)
            )
            # VectorHit.score = (1 + cosine) / 2. ImageIndex consumes cosine distance.
            return [
                {
                    **{key: hit.payload.get(key) for key in IMAGE_FIELDS},
                    "_distance": 2 * (1 - hit.score),
                }
                for hit in hits
            ]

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
        entries = [_record(row) for row in rows]
        with writer_lock(self.config, IMAGE_TABLE_NAME), self._client() as client:
            width = client.dimensions(IMAGE_TABLE_NAME)
            if width is None:
                if not entries:
                    return
                client.create(IMAGE_TABLE_NAME, dimensions)
                width = client.dimensions(IMAGE_TABLE_NAME)
            if width != dimensions:
                raise ImageIndexDimensionMismatch("图片索引维度不匹配", width, dimensions)
            if entries:
                for start in range(0, len(entries), IMAGE_BATCH_SIZE):
                    client.write(
                        IMAGE_TABLE_NAME,
                        entries[start : start + IMAGE_BATCH_SIZE],
                        insert_only=False,
                    )
                client.publish(IMAGE_TABLE_NAME)
            # Stable publication/asset keys make patches idempotent. Prune only on a
            # complete replacement and only after all submitted rows are visible.
            if replace:
                terms = list(
                    filters(scope, keep=keep_assets, keep_urls=() if keep_assets else keep_urls)
                )
                if entries:
                    terms.append(("identity_key", [entry.id for entry in entries], True))
                self._delete(client, terms)

    @staticmethod
    def _delete(client: RemoteBackend, terms: list[tuple[str, list[str], bool]]) -> None:
        query = _query(terms)
        if query is None:
            raise ImageIndexInputError("An image deletion requires an explicit scope")
        if query is not False:
            client.delete_filtered(IMAGE_TABLE_NAME, query)
            client.publish(IMAGE_TABLE_NAME)

    def delete(
        self,
        scope: ImageScope,
        *,
        obsolete: dict[AssetKey, str] | None = None,
        keep: tuple[AssetKey, ...] | None = None,
    ) -> None:
        if not any(filters(scope)):
            raise ImageIndexInputError("An image deletion requires an explicit scope")
        terms = list(filters(scope, obsolete=obsolete, keep=keep))
        with writer_lock(self.config, IMAGE_TABLE_NAME), self._client() as client:
            if client.dimensions(IMAGE_TABLE_NAME) is not None:
                self._delete(client, terms)
