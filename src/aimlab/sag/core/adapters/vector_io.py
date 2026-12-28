"""Projected float32 vectors for export, verification and copies between partitions."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from aimlab.sag.core.adapters.capabilities import Capability
from aimlab.sag.core.storage.index_schemas import INDEX_SCHEMAS, dimensions_for_index
from aimlab.sag.exceptions import InvalidInputError


async def read_batches(
    store: Any,
    collection: str,
    fields: Sequence[str],
    *,
    ids: Sequence[str] | None,
    data_source_id: str | None,
    required_fields: Sequence[str],
    batch_size: int,
) -> AsyncIterator[Any]:
    """Keep Arrow columns on native stores, with bounded projections on server stores."""
    import pyarrow as pa

    if batch_size < 1 or (ids is None and not data_source_id):
        raise InvalidInputError("Specify IDs or a partition and a positive vector batch size")
    if any(
        not name.isascii()
        or not name.isidentifier()
        or not (name == "vector" or name.endswith("_vector"))
        for name in (*fields, *required_fields)
    ):
        raise InvalidInputError("Expected vector field names")
    if ids is not None and not ids:
        return
    raw = store._raw()
    if Capability.VECTOR_SCAN in store.capabilities:
        async for batch in raw.read_vector_batches(
            collection,
            fields,
            ids=ids,
            data_source_id=data_source_id,
            required_fields=required_fields,
            batch_size=batch_size,
        ):
            yield batch
        return

    if ids is None:
        raise InvalidInputError("This adapter requires explicit vector IDs")
    names = list(dict.fromkeys(["id", "data_source_id", *fields]))
    schema = INDEX_SCHEMAS.get(collection)
    shared = set(fields).intersection(schema.vector_fields) if schema else set()
    shared_type = None
    for start in range(0, len(ids), batch_size):
        group = ids[start : start + batch_size]
        rows = await raw.get_documents(
            collection,
            group,
            include_vector=True,
            fields=names,
            required_fields=required_fields,
            routing=data_source_id,
        )
        if not rows:
            continue
        if shared and shared_type is None:
            # Declared columns share a width. If the first projection is entirely
            # null and unconfigured, keep list<float32> for the whole stream.
            width = next(
                (len(v) for row in rows for key in shared if (v := row.get(key)) is not None),
                dimensions_for_index(store._storage_mode, collection, store._embedding_dimensions),
            )
            shared_type = pa.list_(pa.float32(), width or -1)
        columns = {
            key: pa.array([row.get(key) for row in rows], type=pa.string())
            for key in ("id", "data_source_id")
        }
        for field in fields:
            vectors = [row.get(field) for row in rows]
            dtype = shared_type if field in shared else None
            if dtype is None:
                size = next((len(vector) for vector in vectors if vector is not None), -1)
                dtype = pa.list_(pa.float32(), size)
            columns[field] = pa.array(vectors, type=dtype)
        yield pa.record_batch(columns)
