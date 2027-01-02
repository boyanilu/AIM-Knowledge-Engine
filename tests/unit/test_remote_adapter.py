"""Cross-provider adapter invariants. No sockets or external storage."""

from __future__ import annotations

import asyncio
import ssl
import struct
from threading import Event
from unittest.mock import Mock, call

import httpx
import pyarrow as pa
import pytest

from aimlab.sag.config import MilvusVectorConfig, QdrantVectorConfig
from aimlab.sag.core.adapters import remote_adapter as remote
from aimlab.sag.core.adapters.models import Filter, VectorHit, VectorQuery, VectorRecord
from aimlab.sag.core.storage.remote_backend import RemoteBackend, _tls_context, make_backend
from aimlab.sag.exceptions import (
    ConfigError,
    InvalidInputError,
    StorageError,
    StorageSchemaMismatchError,
    VectorSyncError,
)

ENTITIES = "entity_vectors"
CHUNKS = "source_chunks"
RELATIONS = "event_entity_vectors"
ORIGIN = "https://test.invalid"
SCOPE = Filter.eq("data_source_id", "partition")


@pytest.fixture
def pair(monkeypatch):
    store = Mock(spec=RemoteBackend)
    store.name.side_effect = lambda key: "test__" + key
    store.dimensions.return_value = 2
    store.scan.return_value = iter(())
    store.collection_names.return_value = ["test__" + ENTITIES, "other__" + CHUNKS]
    factory = Mock(return_value=store)
    monkeypatch.setattr(remote, "make_backend", factory)
    adapter = remote.QdrantVectorStoreAdapter(QdrantVectorConfig(url=ORIGIN))
    factory.assert_not_called()
    return adapter, store


async def test_configuration_and_connection_lifecycle(pair):
    with pytest.raises(ConfigError):
        remote.QdrantVectorStoreAdapter(MilvusVectorConfig(url=ORIGIN))
    with pytest.raises(ConfigError):
        await remote.MilvusVectorStoreAdapter().ping()
    adapter, store = pair
    await adapter.ping()
    store.ping.assert_called_once()
    assert await adapter.schema_object_names() == {ENTITIES}
    await adapter.publish([ENTITIES, ENTITIES])
    store.publish.assert_called_once_with(ENTITIES)
    await adapter.close()
    await adapter.close()
    store.close.assert_called_once()
    store.dimensions.return_value = None
    assert await adapter.query(ENTITIES, VectorQuery()) == []
    store.scan.assert_not_called()


def test_http_policy_and_error_boundaries(monkeypatch):
    key = "test-secret"
    monkeypatch.setenv("SSL_CERT_FILE", "absent-test-bundle.pem")
    first = make_backend(MilvusVectorConfig(url=ORIGIN, api_key=key))
    other = make_backend(QdrantVectorConfig(url=ORIGIN, api_key=key))
    try:
        assert _tls_context().check_hostname and _tls_context().verify_mode == ssl.CERT_REQUIRED
        assert first.client.headers["authorization"] == f"Bearer {key}"
        assert (
            other.client.headers["api-key"] == key and "authorization" not in other.client.headers
        )
        assert not first.client.trust_env and not other.client.follow_redirects
        wire = first.checked(httpx.Response(200, text='{"code":0,"vector":[-0,0,1.5]}'))
        assert type(wire["code"]) is int
        assert struct.pack("<3f", *wire["vector"]) == struct.pack("<3f", -0.0, 0, 1.5)
        for path in ("//elsewhere.invalid", ORIGIN):
            with pytest.raises(InvalidInputError):
                first.request("GET", path)
        fault = Mock(side_effect=httpx.ConnectError("https://test.invalid/" + key))
        monkeypatch.setattr(first.client, "request", fault)
        with pytest.raises(StorageError) as error:
            first.request("GET", "/")
        assert key not in str(error.value) and ORIGIN not in str(error.value)
        assert error.value.retryable
        for code, body in [
            (503, key),
            (408, key),
            (429, key),
            (401, key),
            (301, key),
            (200, key),
            (200, "[]"),
        ]:
            with pytest.raises(StorageError) as error:
                first.checked(httpx.Response(code, text=body))
            assert key not in str(error.value)
            assert error.value.retryable is (code in (408, 429, 503))
    finally:
        first.close()
        other.close()


async def test_infer_first_dimension_after_a_null_and_preserve_payload(pair):
    adapter, store = pair
    store.dimensions.side_effect = [None, None, None, 2]
    empty = VectorRecord("a", {"vector": None})
    assert (await adapter.upsert(ENTITIES, [empty])).failure_count == 1
    store.create.assert_not_called()
    valid = VectorRecord("b", {"id": "b", "name": "名称"}, {"vector": [1.0, 2.0]})
    assert (await adapter.upsert(ENTITIES, [empty, valid])).succeeded_ids == ("a", "b")
    store.create.assert_called_once_with(ENTITIES, 2)
    rows = store.write.call_args.args[1]
    assert rows == [VectorRecord("a"), VectorRecord("b", {"name": "名称"}, valid.vectors)]
    assert valid.payload["id"] == "b"
    with pytest.raises(InvalidInputError):
        await adapter.insert_many(ENTITIES, [valid, valid])
    with pytest.raises(InvalidInputError):
        await adapter.upsert(ENTITIES, [VectorRecord("a", {"_id": "b"})])


@pytest.mark.parametrize("vectors", [{"vector": [1.0]}, {"vector": [0.0, 0.0]}, {"bogus": [1, 1]}])
async def test_invalid_rows_rejected_before_first_write(pair, vectors):
    adapter, store = pair
    assert (
        await adapter.upsert(ENTITIES, [VectorRecord("a"), VectorRecord("b", vectors=vectors)])
    ).failure_count == 2
    store.write.assert_not_called()
    with pytest.raises(StorageSchemaMismatchError):
        await adapter.validate_schema_object(ENTITIES, 10)
    with pytest.raises(InvalidInputError):
        await adapter.validate_schema_object("document_images", None)
    with pytest.raises(StorageSchemaMismatchError):
        await remote.MilvusVectorStoreAdapter(
            MilvusVectorConfig(url=ORIGIN), storage_mode="lite"
        ).create_schema_object(CHUNKS, 5)
    store.create.assert_not_called()


async def test_mixed_insert_and_partial_receipts(pair):
    adapter, store = pair
    rows = [VectorRecord(str(i)) for i in range(129)]
    store.scan.side_effect = [iter([rows[0]]), iter(()), StorageError("private detail")]
    store.write.side_effect = [None, remote.PartialWriteError(["67"])]
    result = await adapter.insert_many(ENTITIES, rows)
    assert result.succeeded_ids == tuple(str(i) for i in range(1, 64)) + ("67",)
    assert {item.id for item in result.failed_items} == {r.id for r in rows} - set(
        result.succeeded_ids
    )
    assert "private detail" not in repr(result)
    assert store.write.call_args_list == [
        call(ENTITIES, rows[1:64], insert_only=True),
        call(ENTITIES, rows[64:128], insert_only=True),
    ]
    store.delete.side_effect = [None, TimeoutError("private detail")]
    deleted = await adapter.delete(ENTITIES, [r.id for r in rows])
    assert deleted.success_count == 128 and deleted.failed_items[0].id == "128"
    assert "private detail" not in repr(deleted)


async def test_id_lookup_deduplicates_and_restores_order(pair):
    adapter, store = pair
    a, b = VectorRecord("a"), VectorRecord("b")
    store.scan.side_effect = [iter([a, b]), iter([a, a]), iter([b])]
    assert await adapter.get_many(ENTITIES, ["b", "c", "a", "b"]) == [b, a, b]
    assert store.scan.call_args.args[1] == Filter.one_of("id", ["b", "c", "a"])
    for _ in range(2):
        with pytest.raises(StorageError):
            await adapter.get_many(ENTITIES, ["a"])


async def test_cancel_and_close_drain_dispatched_batches(pair):
    adapter, store = pair
    entered, release = Event(), Event()

    def block(collection, ids):
        entered.set()
        assert release.wait(timeout=5)

    store.delete.side_effect = block
    deleting = asyncio.create_task(adapter.delete(ENTITIES, [str(i) for i in range(129)]))
    assert await asyncio.to_thread(entered.wait, 5)
    deleting.cancel()
    closing = asyncio.create_task(adapter.close())
    try:
        while not adapter._closing.locked():
            await asyncio.sleep(0)
        deleting.cancel()
        assert not closing.done() and not deleting.done()
        store.close.assert_not_called()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await deleting
    await closing
    assert store.delete.call_count == 2
    assert store.method_calls[-1] == call.close()
    assert adapter._client is None


async def test_date_sort_keeps_page_leaders_across_time_zones(pair):
    adapter, store = pair
    store.scan.return_value = iter(
        [
            *(
                VectorRecord(str(i), {"created_time": "2026-05-05T10:00:00+08:00"})
                for i in range(512)
            ),
            VectorRecord("utc", {"created_time": "2026-05-05T05:00:00Z"}),
            VectorRecord("naive", {"created_time": "2026-05-05T03:00:00"}),
        ]
    )
    hits = await adapter.query(ENTITIES, VectorQuery(sort=(("created_time", "desc"),), limit=2))
    assert [hit.id for hit in hits] == ["utc", "naive"]


async def test_order_and_collapse_precede_limit(pair):
    adapter, store = pair
    store.scan.return_value = iter(
        [
            VectorRecord("a", {"source_id": "s", "rank": 1}),
            VectorRecord("b", {"source_id": "t"}),
            VectorRecord("c", {"source_id": "s", "rank": 2}),
            VectorRecord("d", {"rank": 3}),
        ]
    )
    request = VectorQuery(
        filters=SCOPE, sort=(("rank", "desc"),), distinct_field="source_id", limit=2
    )
    hits = await adapter.query(CHUNKS, request)
    assert [h.id for h in hits] == ["c", "b"]
    assert store.scan.call_args.args[1] == SCOPE
    store.search.assert_not_called()


async def test_ranked_search_forwards_scope_and_rejects_malformed_data(pair):
    adapter, store = pair
    hit = VectorHit("a", 0.8, {})
    assert await adapter.query(ENTITIES, VectorQuery(filters=SCOPE)) == []
    store.search.return_value = [hit]
    for request in (
        VectorQuery(vector=[1.0, 0.0], filters=SCOPE, limit=1),
        VectorQuery(text="名称", text_fields=("name^2", "description"), filters=SCOPE, limit=1),
    ):
        assert await adapter.query(ENTITIES, request) == [hit]
        store.search.assert_called_with(ENTITIES, request)
    for request in (
        VectorQuery(vector=[1.0]),
        VectorQuery(text="x", text_fields=("name^nan",)),
        VectorQuery(text="x", text_fields=("other",)),
    ):
        with pytest.raises(InvalidInputError):
            await adapter.query(ENTITIES, request)
    assert store.search.call_count == 2
    for results in ([hit, hit], [VectorHit("a", float("nan"), {})]):
        store.search.return_value = results
        with pytest.raises(StorageError):
            await adapter.query(ENTITIES, VectorQuery(vector=[1, 1]))


async def test_arrow_partition_stream_and_relation_projection(pair):
    adapter, store = pair
    payload = {"data_source_id": "partition"}
    vector = [0.25, 1.0]
    store.scan.return_value = iter(
        [
            VectorRecord("1", payload, {"content_vector": vector}),
            VectorRecord("2", payload),
            VectorRecord("3", payload, {"content_vector": vector, "heading_vector": vector}),
        ]
    )
    fields = ["content_vector", "heading_vector"]
    batches = [
        batch
        async for batch in adapter.read_vector_batches(
            CHUNKS,
            fields,
            data_source_id="partition",
            required_fields=["content_vector"],
            batch_size=1,
        )
    ]
    assert [batch.column("id")[0].as_py() for batch in batches] == ["1", "3"]
    assert batches[0].schema.field("heading_vector").type == pa.list_(pa.float32(), 2)
    assert batches[0].column("heading_vector").null_count == 1
    store.scan.assert_called_once_with(CHUNKS, SCOPE, include_vectors=True, batch_size=1)
    with pytest.raises(InvalidInputError):
        await anext(adapter.read_vector_batches(CHUNKS, fields))
    assert not [batch async for batch in adapter.read_vector_batches(CHUNKS, fields, ids=[])]
    relation = {"entity_id": "e", "event_id": "v"}
    store.scan.return_value = iter(
        [VectorRecord("1", relation, {"vector": vector}), VectorRecord("2", relation)]
    )
    assert await adapter.fetch_relation_vectors(RELATIONS, filters=SCOPE) == [
        {**relation, "vector": vector}
    ]


async def test_partition_receipts_require_exact_scope_and_verified_removal(pair):
    adapter, store = pair
    row = VectorRecord("a", {"data_source_id": "partition"})
    store.scan.side_effect = [iter([row]), iter(()), iter(())]
    events = []

    async def progress(plan, receipt):
        events.append((plan, receipt))

    receipts = await adapter.delete_partition("partition", on_progress=progress)
    assert [r.deleted_rows for r in receipts] == [1, None, None, None]
    assert events[0][1] is None and [item for _, item in events[1:]] == list(receipts)
    assert (await adapter.delete_partition("partition"))[0].deleted_rows == 0
    assert store.delete_filtered.call_args_list == [call(ENTITIES, SCOPE)]
    store.publish.assert_called_once_with(ENTITIES)
    with pytest.raises(InvalidInputError):
        await adapter.delete_partition(" ")
    store.scan.side_effect = [
        iter([VectorRecord("x", {"data_source_id": "other"})]),
        iter([row]),
        iter([row]),
    ]
    with pytest.raises(VectorSyncError):
        await adapter.delete_partition("partition")
    store.delete_filtered.assert_called_once()
    with pytest.raises(VectorSyncError):
        await adapter.delete_partition("partition")
