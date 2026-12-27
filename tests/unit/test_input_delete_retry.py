"""显式重发范围删除能接管不可重试失败，同时保留删除屏障。"""

from __future__ import annotations

import asyncio

import pytest

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.exceptions import ResourceBusyError, StaleFenceError, StorageError
from aimlab.sag.operations import DeleteDataSourceRequest, OperationContext, ProcessSourceRequest
from aimlab.sag.pipeline import ArticleSource, ExtractionOptions, SourceDescriptor

_RANGE_ID = "11111111-1111-1111-1111-111111111111"
_SOURCE_ID = "22222222-2222-2222-2222-222222222222"


def _context(operation_id: str, token: int) -> OperationContext:
    return OperationContext(
        operation_id=operation_id,
        idempotency_key=operation_id,
        request_digest="a" * 64,
        fence_scope=_RANGE_ID,
        fence_token=token,
        owner_id="worker",
        isolation="input",
    )


def _processing_request(operation_id: str = "process") -> ProcessSourceRequest:
    return ProcessSourceRequest(
        context=_context(operation_id, 1),
        source=ArticleSource(
            content="A document whose persisted projections must eventually be removed.",
            descriptor=SourceDescriptor(
                data_source_id=_RANGE_ID, source_id=_SOURCE_ID, source_type="article"
            ),
        ),
        extraction_options=ExtractionOptions(contract="minimal"),
    )


@pytest.fixture
async def engine(tmp_path, monkeypatch):
    config = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "data"),
        llm=LLMConfig(api_key="local", model="local", max_retries=0),
        embedding=EmbeddingConfig(model="local", schema_dimensions=32, max_retries=0),
    )
    async with DataEngine(config, data_source_id=_RANGE_ID) as instance:

        async def embeddings(texts):
            return [[1.0] * 32 for _ in texts]

        async def extraction(*args, **kwargs):
            return {"type": "response", "data": {"items": []}}

        monkeypatch.setattr(instance.resources.embedding, "batch_generate", embeddings)
        monkeypatch.setattr(instance.resources.llm, "chat_with_schema", extraction)
        monkeypatch.setattr(instance.resources.llm, "chat_with_schema_once", extraction)
        ready = await instance.process_source(_processing_request())
        assert ready.status == "succeeded", ready.failure_message
        yield instance, ready.result["chunk_ref"]["chunk_ids"]


async def test_new_range_delete_can_finish_after_permanent_failure(
    engine, monkeypatch, committed_receipt
):
    instance, chunk_ids = engine
    deletion = DeleteDataSourceRequest(context=_context("delete", 2), data_source_id=_RANGE_ID)
    vector = instance.resources.vector
    original_delete = vector.delete_partition
    pending_partitions = []

    async def unavailable(partition, **kwargs):
        pending_partitions.append(partition)
        raise StorageError("provider rejected deletion", retryable=False)

    monkeypatch.setattr(vector, "delete_partition", unavailable)
    failed = await instance.delete_data_source(deletion)
    assert failed.status == "failed" and failed.retryable is False
    assert failed.checkpoint == "delete_hidden"
    committed_failure = await committed_receipt(instance, failed)
    assert await instance.delete_data_source(deletion) == committed_failure
    with pytest.raises(ResourceBusyError):
        await instance.process_source(_processing_request("blocked-writer"))
    for token in (1, 2):
        with pytest.raises(ResourceBusyError):
            await instance.delete_data_source(
                DeleteDataSourceRequest(
                    context=_context(f"non-increasing-delete-{token}", token),
                    data_source_id=_RANGE_ID,
                )
            )
    assert await instance.delete_data_source(deletion) == committed_failure

    monkeypatch.setattr(vector, "delete_partition", original_delete)
    replacement = DeleteDataSourceRequest(
        context=_context("replacement-delete", 3), data_source_id=_RANGE_ID
    )
    deleted = await instance.delete_data_source(replacement)
    assert deleted.status == "succeeded", deleted.failure_message
    committed = await committed_receipt(instance, deleted)
    assert await instance.delete_data_source(replacement) == committed
    for chunk_id in chunk_ids:
        assert await instance.read_chunk(_SOURCE_ID, chunk_id) is None
    assert pending_partitions == [_RANGE_ID]
    assert not await vector.get_many("source_chunks", chunk_ids)
    with pytest.raises(StaleFenceError):
        await instance.delete_data_source(deletion)


async def test_running_range_delete_still_blocks_replacement_and_writers(engine, monkeypatch):
    instance, _ = engine
    deletion = DeleteDataSourceRequest(context=_context("delete", 1), data_source_id=_RANGE_ID)
    vector = instance.resources.vector
    original_delete = vector.delete_partition
    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed_delete(partition, **kwargs):
        started.set()
        await release.wait()
        return await original_delete(partition, **kwargs)

    monkeypatch.setattr(vector, "delete_partition", delayed_delete)
    running = asyncio.create_task(instance.delete_data_source(deletion))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        with pytest.raises(ResourceBusyError):
            await instance.delete_data_source(
                DeleteDataSourceRequest(
                    context=_context("replacement-delete", 2), data_source_id=_RANGE_ID
                )
            )
        with pytest.raises(ResourceBusyError):
            await instance.process_source(_processing_request("blocked-writer"))
    finally:
        release.set()
        result = await running
    assert result.status == "succeeded", result.failure_message


async def test_retryable_range_delete_keeps_exact_replay_path(engine, monkeypatch):
    instance, _ = engine
    deletion = DeleteDataSourceRequest(context=_context("delete", 1), data_source_id=_RANGE_ID)
    vector = instance.resources.vector
    original_delete = vector.delete_partition

    async def unavailable(partition, **kwargs):
        raise StorageError("provider temporarily unavailable", retryable=True)

    monkeypatch.setattr(vector, "delete_partition", unavailable)
    failed = await instance.delete_data_source(deletion)
    assert failed.status == "failed" and failed.retryable is True
    with pytest.raises(ResourceBusyError):
        await instance.delete_data_source(
            DeleteDataSourceRequest(
                context=_context("replacement-delete", 2), data_source_id=_RANGE_ID
            )
        )
    monkeypatch.setattr(vector, "delete_partition", original_delete)
    result = await instance.delete_data_source(deletion)
    assert result.status == "succeeded", result.failure_message


@pytest.mark.parametrize("writer", ["admitted", "provisioned"])
async def test_ready_delete_replay_preserves_new_unpublished_input(
    engine, committed_receipt, writer
):
    from aimlab.sag.core.adapters import VectorRecord

    instance, _ = engine
    deletion = DeleteDataSourceRequest(context=_context("delete", 2), data_source_id=_RANGE_ID)
    result = await instance.delete_data_source(deletion)
    assert result.status == "succeeded"
    committed = await committed_receipt(instance, result)
    if writer == "admitted":
        # A new command can own vectors before publishing a manifest.
        request = _processing_request("replacement")
        request = request.model_copy(update={"context": _context("replacement", 3)})
        await instance._operations().begin_process(request)
    else:
        # An OCTX restore provisions the SQL owner and writes vectors directly.
        assert await instance.ensure_data_source("replacement") == _RANGE_ID
    store = instance.resources.vector
    rows = [VectorRecord("new", {"data_source_id": _RANGE_ID}, {"content_vector": [1.0] * 32})]
    assert (await store.upsert("source_chunks", rows)).success_count == 1
    assert await instance.delete_data_source(deletion) == committed
    assert await store.get_many("source_chunks", ["new"])
