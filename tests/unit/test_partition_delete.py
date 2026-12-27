"""A whole-source delete must also retire vectors with no surviving SQL owner."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.core.adapters import VectorRecord
from aimlab.sag.core.adapters.defaults import ESVectorStore
from aimlab.sag.core.storage.elasticsearch import ElasticsearchClient
from aimlab.sag.exceptions import InvalidInputError, VectorSyncError
from aimlab.sag.operations import DeleteDataSourceRequest, OperationContext

SOURCE = "pilot's-array"
PEER = "Pilot's-array"


def _request():
    return DeleteDataSourceRequest(
        data_source_id=SOURCE,
        context=OperationContext(
            operation_id="sweep",
            idempotency_key="sweep",
            request_digest="a" * 64,
            owner_id="worker",
            fence_scope=SOURCE,
            fence_token=1,
            isolation="input",
        ),
    )


@pytest.fixture
async def engine(tmp_path):
    config = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "engine"),
        llm=LLMConfig(api_key="local", model="local", max_retries=0),
        embedding=EmbeddingConfig(model="local", schema_dimensions=16, max_retries=0),
    )
    async with DataEngine(config, data_source_id=SOURCE) as engine:
        yield engine


async def _seed(vector):
    records = [
        VectorRecord(key, {"data_source_id": source}, {"content_vector": [0.25] * 16})
        for key, source in (("orphan", SOURCE), ("keep", PEER), ("space", SOURCE + " "))
    ]
    result = await vector.upsert("source_chunks", records)
    assert not result.failed_items


async def test_orphans_do_not_require_relational_children(engine, monkeypatch):
    from lancedb.table import AsyncTable

    vector = engine.resources.vector
    await _seed(vector)
    request = _request()
    result = await engine.delete_data_source(request)
    assert result.status == "succeeded", result.failure_message
    rows = await vector.get_many("source_chunks", ["orphan", "keep", "space"])
    assert {row.id for row in rows} == {"keep", "space"}

    # Old versions could acknowledge an empty graph despite uncommitted vector cleanup.
    await _seed(vector)
    committed = await engine.get_operation_status(request.context.operation_id)
    with monkeypatch.context() as patch:
        patch.setattr(AsyncTable, "delete", AsyncMock(side_effect=OSError("offline")))
        with pytest.raises(VectorSyncError):
            await engine.delete_data_source(request)
    assert await engine.get_operation_status(request.context.operation_id) == committed
    assert await vector.get_many("source_chunks", ["orphan"])
    assert await engine.delete_data_source(request) == committed
    assert not await vector.get_many("source_chunks", ["orphan"])


async def test_partition_sweep_retries_after_lost_acknowledgement(engine, monkeypatch):
    from lancedb.table import AsyncTable

    vector = engine.resources.vector
    await _seed(vector)
    request = _request()
    original = AsyncTable.delete
    progress = AsyncMock()

    async def lose_ack(table, predicate):
        result = await original(table, predicate)
        if table.name == "source_chunks":
            raise OSError("lost write acknowledgement")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(AsyncTable, "delete", lose_ack)
        failed = await engine.delete_data_source(request, on_vector_progress=progress)
    assert failed.status == "failed" and failed.retryable and failed.checkpoint == "delete_hidden"
    assert progress.await_count == 4
    progress.reset_mock()
    completed = await engine.delete_data_source(request, on_vector_progress=progress)
    assert completed.status == "succeeded"
    assert progress.await_args_list[0].args == (
        ("entities", "events", "associations", "chunks"),
        None,
    )
    assert [entry.args[1].position for entry in progress.await_args_list[1:]] == list(range(4))
    assert progress.await_args_list[-1].args[1].deleted_rows == 0
    rows = await vector.get_many("source_chunks", ["orphan", "keep", "space"])
    assert {row.id for row in rows} == {"keep", "space"}


async def test_direct_sweep_skips_missing_tables_and_refuses_invalid_ids(tmp_path):
    from aimlab.sag.config import LanceDBVectorConfig
    from aimlab.sag.core.adapters.defaults import LanceDBVectorStore

    store = LanceDBVectorStore(LanceDBVectorConfig(path=str(tmp_path / "partial")))
    try:
        for value in (None, 7, "", " ", "\x00", SOURCE + " "):
            with pytest.raises(InvalidInputError):
                await store.delete_partition(value)
        await store.create_schema_object("source_chunks", 16)
        await _seed(store)
        receipts = await store.delete_partition(SOURCE)
        assert [r.deleted_rows for r in receipts] == [None, None, None, 1]
        assert await store.schema_object_names() == {"source_chunks"}
        assert [r.deleted_rows for r in await store.delete_partition(SOURCE)] == [
            None,
            None,
            None,
            0,
        ]
    finally:
        await store.close()


@pytest.mark.parametrize(
    "failure",
    ["refresh", "timeout", "failed", "conflict", "missing", "remaining", "incomplete_count"],
)
async def test_es_rejects_incomplete_partition_sweep(failure):
    """A partial response must never authorize deletion of the SQL namespace."""
    receipt = {
        "timed_out": False,
        "failures": [],
        "version_conflicts": 0,
        "deleted": 10001,
        "total": 10001,
    }
    if failure == "timeout":
        receipt["timed_out"] = True
    if failure == "failed":
        receipt["failures"] = [{"cause": "failed shard"}]
    if failure == "conflict":
        receipt["version_conflicts"] = 1
    if failure == "missing":
        receipt["deleted"] = 10000
    count = {
        "count": int(failure == "remaining"),
        "_shards": {"failed": int(failure == "incomplete_count")},
    }
    client = SimpleNamespace(
        indices=SimpleNamespace(
            refresh=AsyncMock(return_value={"_shards": {"failed": int(failure == "refresh")}})
        ),
        delete_by_query=AsyncMock(return_value=receipt),
        count=AsyncMock(return_value=count),
    )
    backend = object.__new__(ElasticsearchClient)
    backend.client = client
    backend.schema_index_names = AsyncMock(return_value={"source_chunks"})
    backend.get_mapping = AsyncMock(
        return_value={"properties": {"data_source_id": {"type": "keyword"}}}
    )
    store = ESVectorStore()
    store._client = backend
    with pytest.raises(VectorSyncError) as error:
        await store.delete_partition(SOURCE)
    assert error.value.retryable and error.value.collection == "source_chunks"
    if failure == "refresh":
        client.delete_by_query.assert_not_awaited()
    else:
        client.delete_by_query.assert_awaited_once_with(
            index="source_chunks",
            query={"term": {"data_source_id": SOURCE}},
            refresh=True,
            conflicts="abort",
        )
