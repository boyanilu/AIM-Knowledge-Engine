"""VectorStore implementation shared by the three HTTP collection backends."""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from datetime import UTC, datetime
from itertools import islice
from threading import RLock
from typing import Any, TypeVar

from pydantic_core import to_jsonable_python

from aimlab.sag._async_tasks import finish_on_cancel
from aimlab.sag._safe_error import safe_error_summary
from aimlab.sag.config import RemoteVectorConfig
from aimlab.sag.core.adapters.capabilities import Capability
from aimlab.sag.core.adapters.defaults import _VectorStoreOperations
from aimlab.sag.core.adapters.models import (
    BulkResult,
    FailedItem,
    Filter,
    VectorHit,
    VectorQuery,
    VectorRecord,
)
from aimlab.sag.core.storage.index_schemas import (
    MODE_INDEX_NAMES,
    StorageMode,
    dimensions_for_index,
    valid_cosine_vector,
)
from aimlab.sag.core.storage.remote_backend import (
    PartialWriteError,
    RemoteBackend,
    filter_fields,
    make_backend,
    vector_fields,
    weighted_fields,
    writer_lock,
)
from aimlab.sag.exceptions import (
    ConfigError,
    InvalidInputError,
    StorageError,
    StorageSchemaMismatchError,
)

_T = TypeVar("_T")
_BATCH = 128


def _take(rows: Iterator[VectorRecord], request: VectorQuery) -> list[VectorRecord]:
    kept: list[VectorRecord] = []
    seen: set[Any] = set()
    for row in rows:
        if distinct := request.distinct_field:
            key = row.id if distinct == "id" else row.payload.get(distinct)
            if key is None or key in seen:
                continue
            seen.add(key)
        kept.append(row)
        if len(kept) == request.limit:
            break
    return kept


def _scan(
    store: RemoteBackend,
    collection: str,
    request: VectorQuery,
) -> list[VectorHit]:
    """Backend-filtered reads. Apply ordering before collapse and limit."""
    rows = store.scan(
        collection,
        request.filters,
        include_vectors=request.include_vectors,
        batch_size=512 if request.sort else min(512, max(32, request.limit)),
    )
    fields = filter_fields(collection)
    if request.distinct_field and fields.get(request.distinct_field) in (None, "array"):
        raise InvalidInputError("Expected a scalar distinct field")
    # Sort only the current leaders plus one page. A discarded row can never
    # outrank the K distinct groups already ahead of it, even on a later page.
    kept: list[VectorRecord] = []
    if not request.sort:
        kept = _take(rows, request)
    while request.sort and (page := list(islice(rows, max(512, request.limit)))):
        ordered = kept + page
        ordered.sort(key=lambda row: row.id)
        for field, direction in reversed(request.sort):
            if direction not in ("asc", "desc") or fields.get(field) in (None, "array"):
                raise InvalidInputError("Invalid scalar sort")

            def value(row: VectorRecord, key: str = field) -> Any:
                item = row.id if key == "id" else row.payload.get(key)
                if item is not None and fields[key] == "date":
                    stamp = datetime.fromisoformat(item)
                    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)
                return item

            present = [r for r in ordered if field == "id" or r.payload.get(field) is not None]
            missing = [r for r in ordered if field != "id" and r.payload.get(field) is None]
            present.sort(key=value, reverse=direction == "desc")
            ordered = present + missing
        kept = _take(iter(ordered), request)
    return [
        VectorHit(r.id, 0.0, r.payload, r.vectors if request.include_vectors else {}) for r in kept
    ]


class _RemoteAdapter(_VectorStoreOperations):
    _storage_mode: StorageMode
    _write_size = 64
    capabilities = frozenset(
        {
            Capability.VECTOR_KNN,
            Capability.FILTERED_KNN,
            Capability.LEXICAL_SEARCH,
            Capability.VECTOR_SCAN,
            Capability.UPSERT,
        }
    )

    def __init__(
        self,
        config: RemoteVectorConfig | None = None,
        *,
        storage_mode: StorageMode = "normal",
        embedding_dimensions: int | None = None,
        language: str = "en",
    ) -> None:
        if config is not None and config.provider != self.provider:
            raise ConfigError("Wrong vector store configuration")
        self._config = config
        self._storage_mode = storage_mode
        self._embedding_dimensions = embedding_dimensions
        self._language = language
        self._client: RemoteBackend | None = None
        self._client_lock = RLock()
        self._widths: dict[str, int] = {}
        self._pending: set[asyncio.Task[Any]] = set()
        self._closing = asyncio.Lock()

    def _submit(self, func: Callable[..., _T], *args: Any) -> asyncio.Task[_T]:
        if self._closing.locked():
            raise StorageError("Remote vector adapter is closing")
        job = asyncio.create_task(asyncio.to_thread(func, *args))
        self._pending.add(job)
        job.add_done_callback(self._pending.discard)
        return job

    async def _io(self, func: Callable[..., _T], *args: Any) -> _T:
        # Running threads cannot be cancelled. The caller must not release a
        # partition fence or begin compensation while a request can still write.
        return await finish_on_cancel(self._submit(func, *args))

    def _raw(self) -> RemoteBackend:
        with self._client_lock:
            if self._client is None:
                if self._config is None:
                    raise ConfigError(f"Missing {self.provider} vector configuration")
                self._client = make_backend(self._config, language=self._language)
            return self._client

    def _writer(self, collection: str) -> RLock:
        if self._config is None:
            raise ConfigError(f"Missing {self.provider} vector configuration")
        return writer_lock(self._config, collection)

    def _validate(self, name: str, expected: int | None) -> int | None:
        if name not in MODE_INDEX_NAMES[self._storage_mode]:
            raise InvalidInputError("Unknown vector collection")
        width = self._raw().dimensions(name)
        if width is None:
            self._widths.pop(name, None)
        else:
            if type(width) is not int or width <= 0 or (expected is not None and width != expected):
                raise StorageSchemaMismatchError(f"Unexpected vector width in {name}")
            self._widths[name] = width
        return width

    def _width(self, name: str) -> int | None:
        expected = dimensions_for_index(self._storage_mode, name, self._embedding_dimensions)
        if name in self._widths:
            width = self._widths[name]
            if expected is not None and width != expected:
                raise StorageSchemaMismatchError(f"Unexpected vector width in {name}")
            return width
        return self._validate(name, expected)

    def _create(self, name: str, dimensions: int) -> None:
        with self._writer(name):
            if type(dimensions) is not int or dimensions < 1:
                raise InvalidInputError("Expected positive vector dimensions")
            expected = dimensions_for_index(self._storage_mode, name, self._embedding_dimensions)
            if expected is not None and dimensions != expected:
                raise StorageSchemaMismatchError(f"Unexpected vector width in {name}")
            if self._validate(name, dimensions) is None:
                self._raw().create(name, dimensions)
                if self._validate(name, dimensions) is None:
                    raise StorageError(f"Missing vector collection after creation: {name}")

    async def schema_object_names(self) -> frozenset[str]:
        def present() -> frozenset[str]:
            store = self._raw()
            names = set(store.collection_names())
            return frozenset(
                n for n in MODE_INDEX_NAMES[self._storage_mode] if store.name(n) in names
            )

        return await self._io(present)

    async def validate_schema_object(self, name: str, dimensions: int | None) -> int | None:
        return await self._io(self._validate, name, dimensions)

    async def create_schema_object(self, name: str, dimensions: int) -> None:
        await self._io(self._create, name, dimensions)

    def _by_id(self, collection: str, ids: Sequence[str], include: bool) -> Iterator[VectorRecord]:
        if not ids or self._width(collection) is None:
            return
        unique = list(dict.fromkeys(ids))
        for start in range(0, len(unique), _BATCH):
            group = unique[start : start + _BATCH]
            remaining = set(group)
            for row in self._raw().scan(
                collection, Filter.one_of("id", group), include_vectors=include, batch_size=_BATCH
            ):
                if row.id not in remaining:
                    raise StorageError("Unexpected or duplicate record in ID lookup")
                remaining.remove(row.id)
                yield row

    async def get_many(self, collection: str, ids: Sequence[str]) -> list[VectorRecord]:
        def read() -> list[VectorRecord]:
            found = {row.id: row for row in self._by_id(collection, ids, True)}
            return [found[key] for key in ids if key in found]

        return await self._io(read)

    def _write(
        self, collection: str, records: Sequence[VectorRecord], insert_only: bool
    ) -> BulkResult:
        if not records:
            return BulkResult()
        store = self._raw()
        allowed = set(vector_fields(collection))
        succeeded: list[str] = []
        failed: list[FailedItem] = []
        with self._writer(collection):
            current = self._width(collection)
            width = current or dimensions_for_index(
                self._storage_mode, collection, self._embedding_dimensions
            )
            prepared = []
            for row in records:
                if (
                    any(row.payload.get(k) is not None for k in allowed)
                    or not row.vectors.keys() <= allowed
                ):
                    raise InvalidInputError("Unexpected vector field")
                for vector in row.vectors.values():
                    if not valid_cosine_vector(vector, width):
                        raise InvalidInputError("Invalid vector dimensions or values")
                    width = len(vector)
                metadata = {
                    k: v
                    for k, v in row.payload.items()
                    if k not in allowed and k not in {"id", "_id"}
                }
                prepared.append(VectorRecord(row.id, to_jsonable_python(metadata), row.vectors))
            if current is None:
                if width is None:
                    raise InvalidInputError(
                        "First write requires configured or observed dimensions"
                    )
                self._create(collection, width)
            for start in range(0, len(prepared), self._write_size):
                part = prepared[start : start + self._write_size]
                try:
                    if insert_only:
                        existing = {
                            r.id for r in self._by_id(collection, [r.id for r in part], False)
                        }
                        failed.extend(
                            FailedItem(r.id, "ID already exists") for r in part if r.id in existing
                        )
                        part = [r for r in part if r.id not in existing]
                    if part:
                        store.write(collection, part, insert_only=insert_only)
                except PartialWriteError as error:
                    confirmed = set(error.succeeded_ids)
                    succeeded.extend(r.id for r in part if r.id in confirmed)
                    failed.extend(
                        FailedItem(r.id, safe_error_summary(error))
                        for r in part
                        if r.id not in confirmed
                    )
                except Exception as exc:
                    failed.extend(FailedItem(r.id, safe_error_summary(exc)) for r in part)
                else:
                    succeeded.extend(r.id for r in part)
        return BulkResult(tuple(succeeded), tuple(failed))

    async def _bulk_write(
        self, collection: str, records: Sequence[VectorRecord], *, insert_only: bool
    ) -> BulkResult:
        try:
            return await self._io(self._write, collection, records, insert_only)
        except Exception as exc:
            return BulkResult(
                failed_items=tuple(FailedItem(r.id, safe_error_summary(exc)) for r in records)
            )

    async def query(self, collection: str, request: VectorQuery) -> list[VectorHit]:
        def run() -> list[VectorHit]:
            width = self._width(collection)
            if width is None:
                return []
            if request.vector is not None:
                if request.vector_field not in vector_fields(collection) or not valid_cosine_vector(
                    request.vector, width
                ):
                    raise InvalidInputError("Invalid vector query")
            elif request.text:
                weighted_fields(collection, request)
            else:
                return _scan(self._raw(), collection, request)
            hits = self._raw().search(collection, request)
            if (
                len(hits) > request.limit
                or len({h.id for h in hits}) != len(hits)
                or any(not math.isfinite(h.score) for h in hits)
            ):
                raise StorageError("Invalid search response")
            return hits

        return await self._io(run)

    async def fetch_relation_vectors(
        self, index: str, *, filters: Filter | None = None, size: int = 10000
    ) -> list[dict[str, Any]]:
        hits = await self.query(
            index, VectorQuery(filters=filters, limit=size, include_vectors=True)
        )
        return [
            {
                "entity_id": h.payload["entity_id"],
                "event_id": h.payload["event_id"],
                "vector": h.vectors["vector"],
            }
            for h in hits
            if h.payload.get("event_id") and h.payload.get("entity_id") and "vector" in h.vectors
        ]

    async def read_vector_batches(
        self,
        collection: str,
        fields: Sequence[str],
        *,
        ids: Sequence[str] | None = None,
        data_source_id: str | None = None,
        required_fields: Sequence[str] = (),
        batch_size: int = 500,
    ) -> AsyncIterator[Any]:
        import pyarrow as pa

        if batch_size < 1 or (ids is None and not data_source_id):
            raise InvalidInputError("Expected vector IDs or partition and a positive batch size")
        if not {*fields, *required_fields} <= set(vector_fields(collection)):
            raise InvalidInputError("Expected declared vector fields")
        if ids is not None and not ids:
            return
        width = await self._io(self._width, collection)
        if width is None:
            return
        if ids is None:
            rows = self._raw().scan(
                collection,
                Filter.eq("data_source_id", data_source_id),
                include_vectors=True,
                batch_size=min(batch_size, _BATCH),
            )
        else:
            rows = self._by_id(collection, ids, True)
        projected = (r for r in rows if all(r.vectors.get(k) is not None for k in required_fields))

        def take() -> Any:
            group = list(islice(projected, batch_size))
            if not group:
                return None
            return pa.record_batch(
                {
                    "id": pa.array([r.id for r in group], type=pa.string()),
                    "data_source_id": pa.array(
                        [r.payload.get("data_source_id") for r in group], type=pa.string()
                    ),
                    **{
                        k: pa.array(
                            [r.vectors.get(k) for r in group], type=pa.list_(pa.float32(), width)
                        )
                        for k in fields
                    },
                }
            )

        while (batch := await self._io(take)) is not None:
            yield batch

    async def delete(self, collection: str, ids: Sequence[str]) -> BulkResult:
        def remove() -> BulkResult:
            if not ids:
                return BulkResult()
            succeeded: list[str] = []
            failed: list[FailedItem] = []
            with self._writer(collection):
                if self._width(collection) is None:
                    return BulkResult(succeeded_ids=tuple(ids))
                for start in range(0, len(ids), _BATCH):
                    part = ids[start : start + _BATCH]
                    try:
                        self._raw().delete(collection, part)
                    except Exception as exc:
                        failed.extend(FailedItem(k, safe_error_summary(exc)) for k in part)
                    else:
                        succeeded.extend(part)
            return BulkResult(tuple(succeeded), tuple(failed))

        try:
            return await self._io(remove)
        except Exception as exc:
            return BulkResult(
                failed_items=tuple(FailedItem(k, safe_error_summary(exc)) for k in ids)
            )

    async def _delete_partition_rows(self, collection: str, data_source_id: str) -> int:
        def remove() -> int:
            with self._writer(collection):
                store = self._raw()
                expected = dimensions_for_index(
                    self._storage_mode, collection, self._embedding_dimensions
                )
                if self._validate(collection, expected) is None:
                    raise StorageError("Collection disappeared before partition deletion")
                scope = Filter.eq("data_source_id", data_source_id)

                def matches() -> Iterator[VectorRecord]:
                    return store.scan(collection, scope, include_vectors=False, batch_size=512)

                count = 0
                for row in matches():
                    if row.payload.get("data_source_id") != data_source_id:
                        raise StorageError("Non-matching partition returned from server")
                    count += 1
                if count:
                    store.delete_filtered(collection, scope)
                    store.publish(collection)
                    if next(matches(), None) is not None:
                        raise StorageError("Incomplete partition deletion")
                return count

        return await self._io(remove)

    async def publish(self, collections: Sequence[str]) -> None:
        def publish_all() -> None:
            for collection in dict.fromkeys(collections):
                if self._width(collection) is not None:
                    self._raw().publish(collection)

        await self._io(publish_all)

    async def optimize(self) -> bool:
        await self.publish(MODE_INDEX_NAMES[self._storage_mode])
        return True

    async def ping(self, timeout: float = 5.0) -> None:
        job = self._submit(lambda: self._raw().ping())
        # Preserve the public health-check deadline. close() drains late probes.
        job.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        await asyncio.wait_for(asyncio.shield(job), timeout)

    async def close(self) -> None:
        async def drain() -> None:
            async with self._closing:
                await asyncio.gather(*self._pending, return_exceptions=True)
                with self._client_lock:
                    client, self._client = self._client, None
                    self._widths.clear()
                if client is not None:
                    await asyncio.to_thread(client.close)

        await finish_on_cancel(drain())


class MilvusVectorStoreAdapter(_RemoteAdapter):
    provider = "milvus"
    _write_size = _BATCH


class QdrantVectorStoreAdapter(_RemoteAdapter):
    provider = "qdrant"


class InfinityVectorStoreAdapter(_RemoteAdapter):
    provider = "infinity"
