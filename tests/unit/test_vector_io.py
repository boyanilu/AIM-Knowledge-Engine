"""Public vector copies must preserve float32 and never overwrite existing IDs."""

from contextlib import asynccontextmanager

import pyarrow as pa
import pytest

from aimlab.sag.config import LanceDBVectorConfig
from aimlab.sag.core.adapters import Capability, VectorRecord
from aimlab.sag.core.adapters.defaults import LanceDBVectorStore, OceanBaseVectorStoreAdapter
from aimlab.sag.core.adapters.limited import LimitedVectorStore
from aimlab.sag.exceptions import InvalidInputError


async def test_native_insert_and_projected_partition_scan(tmp_path):
    order = []

    class Governor:
        @asynccontextmanager
        async def slot(self, resource):
            order.append("slot")
            yield

    @asynccontextmanager
    async def fence():
        order.append("guard")
        yield

    values = [0.12345679104328156, -0.9876543283462524, 0.9999999403953552]
    owner = "source'1"
    store = LimitedVectorStore(
        LanceDBVectorStore(LanceDBVectorConfig(path=str(tmp_path)), embedding_dimensions=3),
        Governor(),
    )
    try:
        assert Capability.VECTOR_SCAN in store.capabilities
        first = VectorRecord("key'1", {"data_source_id": owner}, {"content_vector": values})
        second = VectorRecord("other", {"data_source_id": "different"}, {"content_vector": values})
        missing = VectorRecord("empty", {"data_source_id": owner}, {"heading_vector": values})
        with store._bind_write_guard(fence):
            written = await store.insert_many("source_chunks", [first, second, missing])
        assert order == ["guard", "slot"]
        assert written.success_count == 3

        replaced = VectorRecord(first.id, first.payload, {"content_vector": values[::-1]})
        assert (await store.insert_many("source_chunks", [replaced])).failure_count == 1
        with pytest.raises(InvalidInputError):
            await store.insert_many("source_chunks", [first, first])

        scan = [
            batch
            async for batch in store.read_vector_batches(
                "source_chunks", ["content_vector"], data_source_id=owner, batch_size=1
            )
        ]
        assert all(batch.num_rows == 1 for batch in scan)
        assert [row for batch in scan for row in batch.to_pylist()] == [
            {"id": missing.id, "data_source_id": owner, "content_vector": None},
            {"id": first.id, "data_source_id": owner, "content_vector": values},
        ]
        keys = [
            batch
            async for batch in store.read_vector_batches(
                "source_chunks",
                [],
                ids=[first.id, missing.id, "unknown"],
                required_fields=["content_vector"],
            )
        ]
        assert pa.Table.from_batches(keys).to_pylist() == [
            {"id": first.id, "data_source_id": owner}
        ]
        assert (await store.upsert("source_chunks", [replaced])).success_count == 1
        (actual,) = await store.get_many("source_chunks", [first.id])
        assert actual.vectors == replaced.vectors
    finally:
        await store.close()


async def test_server_projection_keeps_width_precision_and_missing_required_rows():
    values = [0.12345679104328156, -0.9876543283462524] * 6
    calls = []

    class Documents:
        async def get_documents(
            self, index, ids, *, include_vector, fields, routing, required_fields
        ):
            assert index == "source_chunks" and include_vector and routing == "s"
            assert fields == ["id", "data_source_id", "content_vector", "heading_vector"]
            assert required_fields == ["content_vector"]
            calls.append(ids)
            return [
                {
                    "id": key,
                    "data_source_id": "s",
                    "content_vector": values,
                    "heading_vector": values if key == "b" else None,
                }
                for key in ids
                if key != "empty"
            ]

    store = OceanBaseVectorStoreAdapter()
    store._client = Documents()
    batches = [
        batch
        async for batch in store.read_vector_batches(
            "source_chunks",
            ["content_vector", "heading_vector"],
            ids=["a", "empty", "b"],
            data_source_id="s",
            required_fields=["content_vector"],
            batch_size=2,
        )
    ]
    assert calls == [["a", "empty"], ["b"]]
    assert [batch["id"][0].as_py() for batch in batches] == ["a", "b"]
    for batch in batches:
        assert batch["content_vector"].type == pa.list_(pa.float32(), len(values))
        assert batch["content_vector"][0].as_py() == values
    table = pa.Table.from_batches(batches)
    assert table["heading_vector"].type == table["content_vector"].type
    assert table["heading_vector"].to_pylist() == [None, values]


@pytest.mark.parametrize("dimensions", [None, 3])
async def test_server_projection_keeps_one_type_after_empty_leading_batches(dimensions):
    class Documents:
        async def get_documents(self, index, ids, **kwargs):
            vector = [1, 2, 3] if ids == ["b"] else None
            return [{"id": ids[0], "heading_vector": vector}]

    store = OceanBaseVectorStoreAdapter(embedding_dimensions=dimensions)
    store._client = Documents()
    batches = [
        batch
        async for batch in store.read_vector_batches(
            "source_chunks", ["heading_vector"], ids=["a", "b", "c"], batch_size=1
        )
    ]
    column = pa.Table.from_batches(batches)["heading_vector"]
    assert column.type == pa.list_(pa.float32(), dimensions or -1)
    assert column.to_pylist() == [None, [1, 2, 3], None]
