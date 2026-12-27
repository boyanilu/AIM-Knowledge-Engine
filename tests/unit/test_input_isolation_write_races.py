"""删除与已在途模型响应竞争时，旧操作不能破坏后续输入或恢复已删数据。"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy

import pytest
from openai.types import CreateEmbeddingResponse

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.core.adapters.models import Filter, VectorQuery
from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
from aimlab.sag.core.ai.embedding import EmbeddingClient
from aimlab.sag.operations import (
    DeleteDataSourceRequest,
    DeleteSourceRequest,
    OperationContext,
    ProcessSourceRequest,
)
from aimlab.sag.pipeline import (
    ArticleSource,
    CancellationToken,
    ExtractionOptions,
    IndexOptions,
    SourceDescriptor,
)

_RANGE_ID = "11111111-1111-1111-1111-111111111111"
_SOURCE_ID = "22222222-2222-2222-2222-222222222222"


def _context(operation_id: str, fence_token: int) -> OperationContext:
    return OperationContext(
        operation_id=operation_id,
        idempotency_key=operation_id,
        request_digest="a" * 64,
        fence_scope=_RANGE_ID,
        fence_token=fence_token,
        owner_id="worker",
        isolation="input",
    )


def _request(
    operation_id: str, fence_token: int, content: str, *, vectors=True, source_id=_SOURCE_ID
):
    return ProcessSourceRequest(
        context=_context(operation_id, fence_token),
        source=ArticleSource(
            content=content,
            descriptor=SourceDescriptor(
                data_source_id=_RANGE_ID,
                source_id=source_id,
                source_type="article",
            ),
        ),
        index_options=IndexOptions(vector_policy="enabled" if vectors else "disabled"),
        extraction_options=ExtractionOptions(contract="minimal"),
    )


def _config(tmp_path):
    return EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "data"),
        llm=LLMConfig(api_key="local", model="local", max_retries=0),
        embedding=EmbeddingConfig(model="local", schema_dimensions=32, max_retries=0),
    )


class _ModelResponses:
    """只替换外部模型响应；解析、持久化和补偿均执行真实实现。"""

    def __init__(self):
        self.embedding_entered = asyncio.Event()
        self.release_embedding = asyncio.Event()
        self.fail_embedding = False
        self.extraction_items = []
        self.extraction_calls = 0
        self.fail_on_text = None
        self.failing_embedding_entered = asyncio.Event()
        self.release_failing_embedding = asyncio.Event()

    async def embeddings(self, client, input_data, **kwargs):
        self.embedding_entered.set()
        await self.release_embedding.wait()
        if self.fail_embedding:
            raise RuntimeError("embedding provider failed")
        texts = [input_data] if isinstance(input_data, str) else input_data
        if self.fail_on_text is not None and any(self.fail_on_text in text for text in texts):
            self.failing_embedding_entered.set()
            await self.release_failing_embedding.wait()
            raise RuntimeError("event embedding provider failed")
        return CreateEmbeddingResponse(
            object="list",
            model="local",
            data=[
                {"object": "embedding", "index": i, "embedding": [1.0] * 32}
                for i in range(len(texts))
            ],
            usage={"prompt_tokens": 1, "total_tokens": 1},
        )


@pytest.fixture
def model_responses(monkeypatch):
    responses = _ModelResponses()

    async def embeddings(client, input_data, **kwargs):
        return await responses.embeddings(client, input_data, **kwargs)

    async def empty_extraction(client, messages, response_schema=None, **kwargs):
        responses.extraction_calls += 1
        return {"type": "response", "data": {"items": deepcopy(responses.extraction_items)}}

    monkeypatch.setattr(EmbeddingClient, "_create_embeddings", embeddings)
    monkeypatch.setattr(BaseLLMClient, "chat_with_schema", empty_extraction)
    monkeypatch.setattr(LLMRetryClient, "chat_with_schema", empty_extraction)
    return responses


async def test_old_index_rollback_preserves_successful_replacement(tmp_path, model_responses):
    """旧索引失败的补偿不能删除相同 source_id 后来成功发布的内容。"""
    model_responses.fail_embedding = True
    old_request = _request("old", 1, "Old document content awaiting embeddings.")
    new_request = _request("new", 3, "New document content after deletion.", vectors=False)
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        old_task = asyncio.create_task(engine.process_source(old_request))
        try:
            await asyncio.wait_for(model_responses.embedding_entered.wait(), timeout=10)
            deletion = await engine.delete_source(
                DeleteSourceRequest(
                    context=_context("delete", 2),
                    data_source_id=_RANGE_ID,
                    source_id=_SOURCE_ID,
                )
            )
            assert deletion.status == "succeeded", deletion.failure_message
            replacement = await engine.process_source(new_request)
            assert replacement.status == "succeeded", replacement.failure_message
            (chunk_id,) = replacement.result["chunk_ref"]["chunk_ids"]
            before = await engine.read_chunk(_SOURCE_ID, chunk_id)
            assert before is not None
            assert before.content == "New document content after deletion."

            model_responses.release_embedding.set()
            old_result = await asyncio.wait_for(old_task, timeout=10)
            assert old_result.status == "failed"
            assert await engine.read_chunk(_SOURCE_ID, chunk_id) == before
            state = await engine.source_state(_SOURCE_ID)
            assert state is not None and state.status == "ready" and state.chunk_count == 1
        finally:
            model_responses.release_embedding.set()
            if not old_task.done():
                old_task.cancel()
            await asyncio.gather(old_task, return_exceptions=True)


@pytest.mark.parametrize("delete_range", [False, True], ids=["source", "range"])
async def test_deleted_input_cannot_regain_vectors_from_old_embedding(
    tmp_path, model_responses, delete_range
):
    """旧 embedding 成功返回也不能给已删除的输入写回物理向量。"""
    request = _request("old", 1, "Document content awaiting embeddings.")
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        old_task = asyncio.create_task(engine.process_source(request))
        try:
            await asyncio.wait_for(model_responses.embedding_entered.wait(), timeout=10)
            context = _context("delete", 2)
            if delete_range:
                deletion = await engine.delete_data_source(
                    DeleteDataSourceRequest(context=context, data_source_id=_RANGE_ID)
                )
            else:
                deletion = await engine.delete_source(
                    DeleteSourceRequest(
                        context=context, data_source_id=_RANGE_ID, source_id=_SOURCE_ID
                    )
                )
            assert deletion.status == "succeeded", deletion.failure_message

            model_responses.release_embedding.set()
            old_result = await asyncio.wait_for(old_task, timeout=10)
            assert old_result.status == "failed"
            # Search 会过滤不可见 generation；需从实际存储边界检查物理删除结果。
            repository = engine._repositories.source_chunks
            remaining = await repository.vector_store.query(
                repository.INDEX_NAME,
                VectorQuery(filters=Filter.eq("source_id", _SOURCE_ID)),
            )
            assert remaining == []
        finally:
            model_responses.release_embedding.set()
            if not old_task.done():
                old_task.cancel()
            await asyncio.gather(old_task, return_exceptions=True)


@pytest.mark.parametrize("cancel_operation", [False, True], ids=["running", "cancelled"])
async def test_delete_waits_for_started_vector_write_then_removes_it(
    tmp_path, model_responses, monkeypatch, cancel_operation
):
    """只在 embedding 后检查一次 fence 无效；删除须覆盖已进入存储的写入。"""
    model_responses.release_embedding.set()
    upsert_entered = asyncio.Event()
    release_upsert = asyncio.Event()
    delete_lock_attempted = asyncio.Event()
    cancellation = CancellationToken()
    request = _request("old", 1, "Document content awaiting vector storage.")
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        repository = engine._repositories.source_chunks
        vector = repository.vector_store.inner
        original_upsert = vector.upsert

        async def paused_upsert(collection, records):
            upsert_entered.set()
            await release_upsert.wait()
            return await original_upsert(collection, records)

        monkeypatch.setattr(vector, "upsert", paused_upsert)
        store = engine._operations()
        original_coordination = store.write_coordination
        delete_task = None

        @asynccontextmanager
        async def observe_delete_lock():
            if asyncio.current_task() is delete_task:
                delete_lock_attempted.set()
            async with original_coordination():
                yield

        monkeypatch.setattr(store, "write_coordination", observe_delete_lock)
        old_task = asyncio.create_task(engine.process_source(request, cancellation=cancellation))
        try:
            await asyncio.wait_for(upsert_entered.wait(), timeout=10)
            if cancel_operation:
                cancellation.cancel()
            delete_task = asyncio.create_task(
                engine.delete_source(
                    DeleteSourceRequest(
                        context=_context("delete", 2),
                        data_source_id=_RANGE_ID,
                        source_id=_SOURCE_ID,
                    )
                )
            )
            await asyncio.wait_for(delete_lock_attempted.wait(), timeout=10)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(delete_task), timeout=0.2)

            release_upsert.set()
            deletion = await asyncio.wait_for(delete_task, timeout=10)
            assert deletion.status == "succeeded", deletion.failure_message
            if cancel_operation:
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(old_task, timeout=10)
            else:
                await asyncio.wait_for(old_task, timeout=10)
            assert (
                await repository.vector_store.query(
                    repository.INDEX_NAME,
                    VectorQuery(filters=Filter.eq("source_id", _SOURCE_ID)),
                )
                == []
            )
        finally:
            release_upsert.set()
            pending = [old_task, *([delete_task] if delete_task is not None else [])]
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)


@pytest.mark.parametrize("publish_other_input", [False, True], ids=["orphan", "shared"])
async def test_failed_input_cleans_only_unreferenced_entity_vectors(
    tmp_path, model_responses, publish_other_input
):
    """A 的实体补偿须保留 B 已发布的共享向量，也不能留下无引用实体。"""
    from sqlalchemy import select

    from aimlab.sag.db import Entity

    model_responses.release_embedding.set()
    model_responses.fail_on_text = "A extracted fact"
    model_responses.extraction_items = [
        {
            "title": "A extracted fact",
            "content": "Acme Corporation completed the database migration.",
            "entities": [
                {"type": "organization", "name": "Acme Corporation", "description": "Company"}
            ],
            "is_valid": True,
        }
    ]
    other_source_id = "33333333-3333-3333-3333-333333333333"
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        failed_task = asyncio.create_task(
            engine.process_source(
                _request("a", 1, "Acme Corporation completed the database migration. " * 4)
            )
        )
        try:
            await asyncio.wait_for(model_responses.failing_embedding_entered.wait(), timeout=10)
            repository = engine._repositories.entities
            vector_query = VectorQuery(filters=Filter.eq("data_source_id", _RANGE_ID))
            before = await repository.vector_store.query(repository.INDEX_NAME, vector_query)
            assert len(before) == 1
            if publish_other_input:
                model_responses.extraction_items[0]["title"] = "B extracted fact"
                replacement = await engine.process_source(
                    _request(
                        "b",
                        1,
                        "Acme Corporation verified the database migration. " * 4,
                        source_id=other_source_id,
                    )
                )
                assert replacement.status == "succeeded", replacement.failure_message
                graph = await engine.read_graph((other_source_id,))
                assert len(graph.entities) == 1
                assert graph.associations

            model_responses.release_failing_embedding.set()
            failed = await asyncio.wait_for(failed_task, timeout=10)
            assert failed.status == "failed"
            after = await repository.vector_store.query(repository.INDEX_NAME, vector_query)
            if publish_other_input:
                graph = await engine.read_graph((other_source_id,))
                assert graph.associations
                assert {hit.id for hit in after} == {entity.id for entity in graph.entities}
            else:
                assert after == []
                async with engine._session_factory() as session:
                    assert list(await session.scalars(select(Entity.id))) == []
        finally:
            model_responses.release_failing_embedding.set()
            if not failed_task.done():
                failed_task.cancel()
            await asyncio.gather(failed_task, return_exceptions=True)


async def test_slow_vector_write_keeps_its_operation_lease(tmp_path, model_responses, monkeypatch):
    """持锁的向量写入超过租约期间，不能因其阻塞了心跳而自行失效。"""
    from datetime import timedelta

    from aimlab.sag import _operation_store

    model_responses.release_embedding.set()
    request = _request("slow", 1, "Document content awaiting slow vector storage.")
    original_clock = _operation_store.database_utcnow
    elapsed = timedelta()

    async def advanced_clock(session):
        return await original_clock(session) + elapsed

    monkeypatch.setattr(_operation_store, "database_utcnow", advanced_clock)
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        vector = engine._repositories.source_chunks.vector_store.inner
        original_upsert = vector.upsert

        async def slow_upsert(collection, records):
            nonlocal elapsed
            result = await original_upsert(collection, records)
            elapsed += timedelta(seconds=request.context.lease_seconds + 1)
            return result

        monkeypatch.setattr(vector, "upsert", slow_upsert)
        result = await engine.process_source(request)
        assert result.status == "succeeded", result.failure_message
        (chunk_id,) = result.result["chunk_ref"]["chunk_ids"]
        chunk = await engine.read_chunk(_SOURCE_ID, chunk_id)
        assert chunk is not None
        assert chunk.content == "Document content awaiting slow vector storage."


@pytest.mark.parametrize(
    "receipt_kind", ["process", "failed_process", "delete_source", "delete_range"]
)
async def test_range_deletion_invalidates_completed_input_receipts(
    tmp_path, model_responses, monkeypatch, receipt_kind, committed_receipt
):
    """终态回执也必须保留范围删除屏障，不能跨删除返回旧成功结果。"""
    from aimlab.sag.exceptions import LLMAuthError, StaleFenceError

    request = _request("initial", 1, "Completed source content. " * 5, vectors=False)
    if receipt_kind == "failed_process":
        request = _request("initial", 1, "Document requiring model extraction. " * 5, vectors=False)

        async def reject_model(client, messages, response_schema=None, **kwargs):
            model_responses.extraction_calls += 1
            raise LLMAuthError("model authentication failed")

        monkeypatch.setattr(BaseLLMClient, "chat_with_schema", reject_model)
        monkeypatch.setattr(LLMRetryClient, "chat_with_schema", reject_model)

    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        initial = await engine.process_source(request)
        if receipt_kind == "failed_process":
            assert initial.status == "failed" and initial.retryable is False
        else:
            assert initial.status == "succeeded"
        terminal = initial
        replay_request = request
        replay = engine.process_source
        if receipt_kind == "delete_source":
            replay_request = DeleteSourceRequest(
                context=_context("terminal-delete", 2),
                data_source_id=_RANGE_ID,
                source_id=_SOURCE_ID,
            )
            replay = engine.delete_source
        elif receipt_kind == "delete_range":
            replay_request = DeleteDataSourceRequest(
                context=_context("terminal-delete", 2), data_source_id=_RANGE_ID
            )
            replay = engine.delete_data_source
        if receipt_kind in {"delete_source", "delete_range"}:
            terminal = await replay(replay_request)
            assert terminal.status == "succeeded"

        committed = await committed_receipt(engine, terminal)
        model_calls = model_responses.extraction_calls
        assert await replay(replay_request) == committed
        assert model_responses.extraction_calls == model_calls

        deletion = await engine.delete_data_source(
            DeleteDataSourceRequest(
                context=_context("invalidate-range", 3), data_source_id=_RANGE_ID
            )
        )
        assert deletion.status == "succeeded", deletion.failure_message
        with pytest.raises(StaleFenceError):
            await replay(replay_request)


@pytest.mark.parametrize("cleanup_kind", ["delete_source", "failed_generation"])
async def test_cancelled_orphan_delete_drains_before_other_input_reuses_entity(
    tmp_path, model_responses, monkeypatch, cleanup_kind
):
    """取消不能让已发出的实体删除越过 range 锁，误删其他输入随后写入的向量。"""
    model_responses.release_embedding.set()
    model_responses.extraction_items = [
        {
            "title": "A extracted fact",
            "content": "Acme Corporation completed the database migration.",
            "entities": [
                {"type": "organization", "name": "Acme Corporation", "description": "Company"}
            ],
            "is_valid": True,
        }
    ]
    if cleanup_kind == "failed_generation":
        model_responses.fail_on_text = "A extracted fact"
        model_responses.release_failing_embedding.set()
    delete_entered = asyncio.Event()
    release_delete = asyncio.Event()
    admission_entered = asyncio.Event()
    provider_tasks = []
    other_task = None
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        repository = engine._repositories.entities
        vector = repository.vector_store.inner
        original_delete = vector.delete

        async def dispatched_delete(collection, ids):
            if collection != repository.INDEX_NAME:
                return await original_delete(collection, ids)

            async def server_work():
                delete_entered.set()
                await release_delete.wait()
                return await original_delete(collection, ids)

            # Once a server accepts a request, disconnecting its caller does not
            # cancel the side effect. Keep the real LanceDB delete independently
            # scheduled to model that boundary without network access.
            work = asyncio.create_task(server_work())
            provider_tasks.append(work)
            return await asyncio.shield(work)

        monkeypatch.setattr(vector, "delete", dispatched_delete)
        request = _request("a", 1, "Acme Corporation completed the migration. " * 4)
        if cleanup_kind == "delete_source":
            initial = await engine.process_source(request)
            assert initial.status == "succeeded", initial.failure_message
            cleanup_task = asyncio.create_task(
                engine.delete_source(
                    DeleteSourceRequest(
                        context=_context("delete-a", 2),
                        data_source_id=_RANGE_ID,
                        source_id=_SOURCE_ID,
                    )
                )
            )
        else:
            cleanup_task = asyncio.create_task(engine.process_source(request))

        try:
            await asyncio.wait_for(delete_entered.wait(), timeout=10)
            cleanup_task.cancel()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(cleanup_task), timeout=0.2)
            # A second cancellation must not release the range lock either.
            cleanup_task.cancel()
            model_responses.extraction_items[0]["title"] = "B extracted fact"
            store = engine._operations()
            original_coordination = store.write_coordination

            @asynccontextmanager
            async def observe_admission():
                if asyncio.current_task() is other_task:
                    admission_entered.set()
                async with original_coordination():
                    yield

            monkeypatch.setattr(store, "write_coordination", observe_admission)
            other_source_id = "33333333-3333-3333-3333-333333333333"
            other_task = asyncio.create_task(
                engine.process_source(
                    _request(
                        "b",
                        1,
                        "Acme Corporation verified the migration. " * 4,
                        source_id=other_source_id,
                    )
                )
            )
            await asyncio.wait_for(admission_entered.wait(), timeout=10)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(other_task), timeout=0.2)

            release_delete.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(cleanup_task, timeout=10)
            other_result = await asyncio.wait_for(other_task, timeout=10)
            assert other_result.status == "succeeded", other_result.failure_message
            graph = await engine.read_graph((other_source_id,))
            assert graph.associations
            entity_ids = tuple(entity.id for entity in graph.entities)
            records = await repository.vector_store.get_many(repository.INDEX_NAME, entity_ids)
            assert {record.id for record in records} == set(entity_ids)
        finally:
            release_delete.set()
            tasks = [cleanup_task, *provider_tasks]
            if other_task is not None:
                tasks.append(other_task)
            await asyncio.gather(*tasks, return_exceptions=True)
