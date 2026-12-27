"""Projected float32 vectors for export, verification and copies between partitions."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from aimlab.sag.core.adapters.capabilities import Capability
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
        columns = {
            key: pa.array([row.get(key) for row in rows], type=pa.string())
            for key in ("id", "data_source_id")
        }
        for field in fields:
            vectors = [row.get(field) for row in rows]
            width = next((len(vector) for vector in vectors if vector is not None), -1)
            columns[field] = pa.array(vectors, type=pa.list_(pa.float32(), width))
        yield pa.record_batch(columns)
