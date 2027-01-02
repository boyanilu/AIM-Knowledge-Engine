"""离线端到端管线证明(免真机、免网络):stub embedding+LLM,LanceDB+SQLite 跑通全链路。

这是"功能可用"的可复现证据:证明 ``ingest → extract → search`` 在默认零基础设施栈上
真实写库、建向量、可检索。embedding/LLM 用确定性桩替换(monkeypatch core.ai.factory),
不发起任何网络请求。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime

import pytest

import aimlab.sag._operation_store as operation_store_module
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.db import SAGDataSourceManifest
from aimlab.sag.exceptions import (
    CursorExpiredError,
    CursorInvalidError,
    OperationConflictError,
    StaleFenceError,
    StorageError,
)
from aimlab.sag.observability import EngineEvent, OperationEvent, SearchEvent
from aimlab.sag.operations import (
    DeleteDataSourceRequest,
    DeleteSourceRequest,
    OperationContext,
    ProcessSourceRequest,
)
from aimlab.sag.pipeline import (
    ArticleSource,
    ChunkOptions,
    ChunkSetRef,
    ConversationSource,
    EventDetail,
    EventSetRef,
    ExtractionBatchFailure,
    ExtractionOptions,
    FileSource,
    GraphNode,
    IndexOptions,
    ParsedUnit,
    PipelinePlan,
    RecordingSource,
    ReplacePolicy,
    SearchGraph,
    SearchHit,
    SearchOptions,
    SearchOutputOptions,
    SearchRequest,
    SearchResult,
    SearchScope,
    SearchStageError,
    SearchStep,
    SourceDescriptor,
    StageEvent,
    StageEventType,
    StageInputError,
    StageName,
    StalePipelineReferenceError,
)
from aimlab.sag.queries import SearchPageRequest

_DIM = 32

_SAMPLE = """# Acme Corp 融资

Acme Corp 是一家人工智能公司,2024 年 2 月完成 750 万美元种子轮融资,由 Pebblebed 领投。
创始人 Vasilije 此前在一家搜索公司工作。公司总部位于柏林。

## 产品

Acme 的核心产品是一个记忆引擎,帮助 AI agent 管理上下文。
"""


def _fake_vec(text: str, dim: int = _DIM) -> list[float]:
    """把文本哈希成确定性向量。分量取正区间 [0.1,1] → 任意两向量 cosine 恒正,
    保证过召回不被搜索器的 min_score(默认 0.0)阈值全部丢弃(离线证明重在链路,不测排序质量)。"""
    h = hashlib.sha256(text.encode("utf-8")).digest()
    return [0.1 + (h[i % len(h)] / 255.0) * 0.9 for i in range(dim)]


class _FakeEmbeddingClient:
    async def generate(self, text: str) -> list[float]:
        return _fake_vec(text)

    async def batch_generate(self, texts: list[str]) -> list[list[float]]:
        return [_fake_vec(t) for t in texts]


_CANNED_EXTRACTION = {
    "type": "response",
    "data": {
        "items": [
            {
                "title": "Acme 完成种子轮融资",
                "content": "Acme Corp 是一家 AI 公司,完成 750 万美元种子轮融资。",
                "entities": [
                    {"type": "organization", "name": "Acme Corp", "description": "一家 AI 公司"},
                    {"type": "organization", "name": "Pebblebed", "description": "领投方"},
                    {"type": "person", "name": "Vasilije", "description": "创始人"},
                ],
                "is_valid": True,
            }
        ],
    },
}

_CANNED_PARENT_EXTRACTION = {
    "type": "response",
    "data": {
        "items": [
            {
                "title": "Acme 融资并发展记忆引擎",
                "content": "Acme 完成种子轮融资，并开发帮助 AI agent 管理上下文的记忆引擎。",
                "entities": [
                    {
                        "type": "organization",
                        "name": "Acme Corp",
                        "description": "融资并开发记忆引擎的公司",
                    }
                ],
                "is_valid": True,
                "children": [],
            }
        ],
    },
}


@pytest.mark.parametrize("delete_range", [False, True])
@pytest.mark.parametrize("stage", ["index", "extract"])
async def test_isolated_pipeline_cannot_commit_after_delete_admission(
    stub_ai, tmp_path, monkeypatch, delete_range, stage
):
    """Invalidate after preparation, while the original relation rows still exist."""
    from sqlalchemy import select

    from aimlab.sag.db import SourceChunk, SourceEvent

    data_source_id = "11111111-1111-1111-1111-111111111111"
    source_id = "22222222-2222-2222-2222-222222222222"
    request = ProcessSourceRequest(
        context=OperationContext(
            operation_id="isolated-commit",
            idempotency_key="isolated-commit",
            request_digest="a" * 64,
            fence_scope=data_source_id,
            fence_token=1,
            owner_id="worker",
            isolation="input",
        ),
        source=ArticleSource(
            content=_SAMPLE,
            descriptor=SourceDescriptor(
                data_source_id=data_source_id,
                source_id=source_id,
                source_type="article",
                title="Acme",
            ),
        ),
        extraction_options=ExtractionOptions(contract="minimal"),
    )
    committed_events = None
    async with DataEngine(_config(tmp_path), data_source_id=data_source_id) as engine:
        adapter = engine._index_adapter if stage == "index" else engine._extract_adapter
        method = "index_generation" if stage == "index" else "commit_prepared_generation"
        original_commit = getattr(adapter, method)
        model = SourceChunk if stage == "index" else SourceEvent

        async def delete_before_commit(*args, **kwargs):
            nonlocal committed_events
            context = request.context.model_copy(
                update={"operation_id": "delete", "idempotency_key": "delete", "fence_token": 2}
            )
            store = engine._operations()
            if delete_range:
                await store.begin_delete_data_source(
                    DeleteDataSourceRequest(context=context, data_source_id=data_source_id)
                )
            else:
                await store.begin_delete_source(
                    DeleteSourceRequest(
                        context=context, data_source_id=data_source_id, source_id=source_id
                    )
                )
            try:
                return await original_commit(*args, **kwargs)
            finally:
                async with engine._session_factory() as session:
                    committed_events = len((await session.scalars(select(model))).all())

        monkeypatch.setattr(adapter, method, delete_before_commit)
        result = await engine.process_source(request)
        assert result.status == "failed"
        assert committed_events == 0


@pytest.mark.parametrize("entry", ["ingest", "extract"])
async def test_adopted_range_rejects_legacy_stage_writes(stub_ai, tmp_path, entry):
    from sqlalchemy import select

    from aimlab.sag.db import SourceChunk, SourceEvent
    from aimlab.sag.pipeline import ExtractionError
    from aimlab.sag.pipeline import IndexError as PipelineIndexError

    data_source_id = "11111111-1111-1111-1111-111111111111"
    source = ArticleSource(
        content=_SAMPLE,
        descriptor=SourceDescriptor(
            data_source_id=data_source_id,
            source_id="22222222-2222-2222-2222-222222222222",
            source_type="article",
            title="Acme",
        ),
    )
    request = ProcessSourceRequest(
        context=OperationContext(
            operation_id="adopt",
            idempotency_key="adopt",
            request_digest="a" * 64,
            fence_scope=data_source_id,
            fence_token=1,
            owner_id="worker",
            isolation="input",
        ),
        source=source,
        extraction_options=ExtractionOptions(contract="minimal"),
    )
    async with DataEngine(_config(tmp_path), data_source_id=data_source_id) as engine:
        chunks = await engine.ingest(source)
        await engine._operations().begin_process(request)
        with pytest.raises(PipelineIndexError if entry == "ingest" else ExtractionError) as caught:
            if entry == "ingest":
                await engine.ingest(source)
            else:
                await engine.extract(chunks, ExtractionOptions(contract="minimal"))
        assert isinstance(caught.value.__cause__, OperationConflictError)
        async with engine._session_factory() as session:
            assert set((await session.scalars(select(SourceChunk.id))).all()) == set(
                chunks.chunk_ids
            )
            assert (await session.scalars(select(SourceEvent))).all() == []


async def test_isolated_public_delete_preserves_other_input(stub_ai, tmp_path):
    from sqlalchemy import select

    from aimlab.sag.db import EventEntity, SourceEvent

    data_source_id = "11111111-1111-1111-1111-111111111111"

    def request(name, source_id, token):
        return ProcessSourceRequest(
            context=OperationContext(
                operation_id=name,
                idempotency_key=name,
                request_digest="a" * 64,
                fence_scope=data_source_id,
                fence_token=token,
                owner_id="worker",
                isolation="input",
            ),
            source=ArticleSource(
                content=_SAMPLE,
                descriptor=SourceDescriptor(
                    data_source_id=data_source_id,
                    source_id=source_id,
                    source_type="article",
                    title="Acme",
                ),
            ),
            extraction_options=ExtractionOptions(contract="minimal"),
        )

    a = request("a", "22222222-2222-2222-2222-222222222222", 1)
    b = request("b", "33333333-3333-3333-3333-333333333333", 2)
    async with DataEngine(_config(tmp_path), data_source_id=data_source_id) as engine:
        assert (await engine.process_source(a)).status == "succeeded"
        result_b = await engine.process_source(b)
        assert result_b.status == "succeeded"
        context = a.context.model_copy(
            update={"operation_id": "delete-a", "idempotency_key": "delete-a", "fence_token": 3}
        )
        deleted = await engine.delete_source(
            DeleteSourceRequest(
                context=context,
                data_source_id=data_source_id,
                source_id=a.source.descriptor.source_id,
            )
        )
        assert deleted.status == "succeeded", deleted.failure_message
        state_b = await engine.source_state(b.source.descriptor.source_id)
        assert state_b is not None and state_b.status == "ready"
        async with engine._session_factory() as session:
            assert set((await session.scalars(select(SourceEvent.id))).all()) == set(
                result_b.result["event_ref"]["event_ids"]
            )
            assert (await session.scalars(select(EventEntity))).all()
        context = b.context.model_copy(
            update={"operation_id": "delete-all", "idempotency_key": "delete-all", "fence_token": 4}
        )
        deleted_all = await engine.delete_data_source(
            DeleteDataSourceRequest(context=context, data_source_id=data_source_id)
        )
        assert deleted_all.status == "succeeded", deleted_all.failure_message
        async with engine._session_factory() as session:
            assert (await session.scalars(select(SourceEvent))).all() == []


@pytest.fixture
def stub_ai(monkeypatch):
    """桩替换 Engine 持有的 embedding 与 LLM 适配器。"""

    async def _get_adapter_embedding(self):
        del self
        return _FakeEmbeddingClient()

    async def _chat_with_schema(self, messages, response_schema=None, **kwargs) -> dict:
        del response_schema, kwargs
        if messages and "validated child events" in messages[0].content:
            return _CANNED_PARENT_EXTRACTION
        return _CANNED_EXTRACTION

    monkeypatch.setattr(
        "aimlab.sag.core.adapters.defaults.OpenAIEmbeddingAdapter._get",
        _get_adapter_embedding,
        raising=True,
    )
    from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient

    monkeypatch.setattr(BaseLLMClient, "chat_with_schema", _chat_with_schema, raising=True)
    monkeypatch.setattr(LLMRetryClient, "chat_with_schema", _chat_with_schema, raising=True)
    return monkeypatch


def _config(
    tmp_path,
    *,
    storage_mode: str = "normal",
    dimensions: int | None = _DIM,
) -> EngineConfig:
    return EngineConfig(
        storage_mode=storage_mode,  # type: ignore[arg-type]
        data_dir=str(tmp_path / "z"),
        llm=LLMConfig(api_key="stub", model="stub-llm"),
        embedding=EmbeddingConfig(model="stub-emb", schema_dimensions=dimensions),
    )


def _sample_file(tmp_path) -> str:
    p = tmp_path / "sample_article.md"
    p.write_text(_SAMPLE, encoding="utf-8")
    return str(p)


async def test_durable_process_source_replays_exact_terminal_result(
    stub_ai, monkeypatch, tmp_path, committed_receipt
) -> None:
    from sqlalchemy import select

    from aimlab.sag.db import (
        SAGDataSourceManifest,
        SAGSourceManifest,
        SourceChunk,
        SourceEvent,
    )

    data_source_id = "11111111-1111-1111-1111-111111111111"
    source_id = "22222222-2222-2222-2222-222222222222"
    digest = hashlib.sha256(_SAMPLE.encode("utf-8")).hexdigest()
    request = ProcessSourceRequest(
        context=OperationContext(
            operation_id="process-operation-1",
            idempotency_key="publish-version-1",
            request_digest=digest,
            fence_scope=data_source_id,
            fence_token=1,
            owner_id="worker-1",
            lease_seconds=30,
        ),
        source=ArticleSource(
            content=_SAMPLE,
            descriptor=SourceDescriptor(
                data_source_id=data_source_id,
                source_id=source_id,
                source_type="article",
                title="Acme",
            ),
        ),
        extraction_options=ExtractionOptions(contract="minimal"),
    )

    operation_events: list[OperationEvent] = []
    stage_events: list[StageEvent] = []
    async with DataEngine(
        _config(tmp_path),
        data_source_id=data_source_id,
        observer=lambda event: (
            operation_events.append(event) if isinstance(event, OperationEvent) else None
        ),
    ) as engine:
        first = await engine.process_source(request, observer=stage_events.append)
        committed = await committed_receipt(engine, first)
        replay = await engine.process_source(request)
        status = await engine.get_operation_status(request.context.operation_id)

        assert first.status == "succeeded", (
            first.failure_code,
            first.failure_message,
            first.checkpoint,
        )
        assert first.checkpoint == "ready"
        assert first.result is not None
        assert first.result["chunk_ref"]["chunk_ids"]
        assert first.result["event_ref"]["event_ids"]
        assert replay == committed
        assert status == committed
        assert first.attempts == 1
        assert [event.kind for event in operation_events] == [
            "started",
            "checkpoint",
            "checkpoint",
            "checkpoint",
            "checkpoint",
            "checkpoint",
            "checkpoint",
            "completed",
            "replayed",
        ]
        assert [event.checkpoint for event in operation_events if event.kind == "checkpoint"] == [
            "parsed",
            "chunked",
            "indexed",
            "extract_prepared",
            "extracted",
            "ready",
        ]
        assert all(event.duration_seconds >= 0 for event in operation_events)
        extraction_events = [event for event in stage_events if event.stage == StageName.EXTRACT]
        assert [event.type for event in extraction_events] == [
            StageEventType.STARTED,
            StageEventType.PROGRESS,
            StageEventType.SUCCEEDED,
        ]
        assert extraction_events[-1].completed == extraction_events[-1].total
        assert not {
            "operation_id",
            "data_source_id",
            "source_id",
            "owner_id",
        } & set(OperationEvent.model_fields)

        async with engine._session_factory() as session:
            source_manifest = await session.get(
                SAGSourceManifest,
                (data_source_id, source_id),
            )
            data_manifest = await session.scalar(
                select(SAGDataSourceManifest).where(
                    SAGDataSourceManifest.data_source_id == data_source_id
                )
            )
            first_chunks = list(
                (
                    await session.scalars(
                        select(SourceChunk).where(
                            SourceChunk.data_source_id == data_source_id,
                            SourceChunk.source_id == source_id,
                        )
                    )
                ).all()
            )
            first_events = list(
                (
                    await session.scalars(
                        select(SourceEvent).where(
                            SourceEvent.data_source_id == data_source_id,
                            SourceEvent.source_id == source_id,
                        )
                    )
                ).all()
            )
        assert source_manifest is not None
        assert source_manifest.status == "ready"
        assert source_manifest.active_generation_id == first.generation_id
        assert source_manifest.chunk_count > 0
        assert source_manifest.event_count > 0
        assert data_manifest is not None
        assert data_manifest.revision == 1
        assert first_chunks and {row.generation_id for row in first_chunks} == {first.generation_id}
        assert first_events and {row.generation_id for row in first_events} == {first.generation_id}

        old_chunk_ids = set(map(str, first.result["chunk_ref"]["chunk_ids"]))
        vector_store = engine._repositories.source_chunks.vector_store
        original_delete = vector_store.delete

        async def _fail_retired_chunk_cleanup(index, record_ids):
            if index == "source_chunks" and old_chunk_ids.intersection(map(str, record_ids)):
                raise RuntimeError("simulated cleanup outage")
            return await original_delete(index, record_ids)

        monkeypatch.setattr(vector_store, "delete", _fail_retired_chunk_cleanup)

        # A new successful generation switches visibility before cleanup.  Reads
        # immediately reject stale IDs; the durable cleanup ledger then allows the
        # retired generation to be removed or retried after a crash.
        second_content = _SAMPLE + "\n\n## Update\nAcme opened a Shanghai office."
        second = await engine.process_source(
            ProcessSourceRequest(
                context=OperationContext(
                    operation_id="process-operation-2",
                    idempotency_key="publish-version-2",
                    request_digest=hashlib.sha256(second_content.encode("utf-8")).hexdigest(),
                    fence_scope=data_source_id,
                    fence_token=2,
                    owner_id="worker-2",
                    lease_seconds=30,
                ),
                source=ArticleSource(
                    content=second_content,
                    descriptor=request.source.descriptor,
                ),
                extraction_options=ExtractionOptions(contract="minimal"),
            )
        )
        assert second.status == "succeeded"
        assert second.generation_id != first.generation_id
        assert second.result is not None
        old_chunk_id = str(first.result["chunk_ref"]["chunk_ids"][0])
        new_chunk_id = str(second.result["chunk_ref"]["chunk_ids"][0])
        assert await engine.read_chunk(source_id, old_chunk_id) is None
        assert await engine.read_chunk(source_id, new_chunk_id) is not None
        visible = await engine.search(
            SearchRequest(
                query="Acme",
                scope=SearchScope(
                    data_source_ids=(data_source_id,),
                    source_ids=(source_id,),
                ),
                options=SearchOptions(strategy="vector", top_k=20, return_type="chunk"),
            )
        )
        new_chunk_ids = set(map(str, second.result["chunk_ref"]["chunk_ids"]))
        assert visible.chunks
        assert {hit.id for hit in visible.chunks} <= new_chunk_ids
        assert old_chunk_id not in {hit.id for hit in visible.chunks}
        async with engine._session_factory() as session:
            all_generations = set(
                (
                    await session.scalars(
                        select(SourceChunk.generation_id).where(
                            SourceChunk.data_source_id == data_source_id,
                            SourceChunk.source_id == source_id,
                        )
                    )
                ).all()
            )
        assert all_generations == {first.generation_id, second.generation_id}
        monkeypatch.setattr(vector_store, "delete", original_delete)
        assert await engine.reconcile_source(source_id) == ()
        async with engine._session_factory() as session:
            generations_after_reconcile = set(
                (
                    await session.scalars(
                        select(SourceChunk.generation_id).where(
                            SourceChunk.data_source_id == data_source_id,
                            SourceChunk.source_id == source_id,
                        )
                    )
                ).all()
            )
        assert generations_after_reconcile == {second.generation_id}


async def test_operation_status_and_store_mutations_are_namespace_scoped(
    stub_ai,
    tmp_path,
    committed_receipt,
) -> None:
    namespace_a = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    namespace_b = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    operation_id = "namespace-b-operation"
    config = _config(tmp_path)
    request = ProcessSourceRequest(
        context=OperationContext(
            operation_id=operation_id,
            idempotency_key="namespace-b-operation-once",
            request_digest=hashlib.sha256(_SAMPLE.encode("utf-8")).hexdigest(),
            fence_scope=namespace_b,
            fence_token=1,
            owner_id="namespace-b-worker",
            lease_seconds=30,
        ),
        source=ArticleSource(
            content=_SAMPLE,
            descriptor=SourceDescriptor(
                data_source_id=namespace_b,
                source_id="bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbb001",
                source_type="article",
                title="Namespace B",
            ),
        ),
        extraction_options=ExtractionOptions(contract="minimal"),
    )

    async with DataEngine(config, data_source_id=namespace_b) as engine_b:
        completed = await engine_b.process_source(request)
        assert completed.status == "succeeded"
        committed = await committed_receipt(engine_b, completed)

    async with DataEngine(config, data_source_id=namespace_a) as engine_a:
        assert await engine_a.get_operation_status(operation_id) is None
        assert await engine_a._operations().execution(operation_id) is None
        with pytest.raises(OperationConflictError, match="does not exist"):
            await engine_a._operations().fail(
                operation_id,
                code="execution_failed",
                message="must not mutate another namespace",
                retryable=False,
            )

    async with DataEngine(config, data_source_id=namespace_b) as engine_b:
        assert await engine_b.get_operation_status(operation_id) == committed


async def test_durable_process_retry_reuses_prepared_llm_output(
    stub_ai, monkeypatch, tmp_path
) -> None:
    data_source_id = "55555555-5555-5555-5555-555555555555"
    source_id = "66666666-6666-6666-6666-666666666666"
    request = ProcessSourceRequest(
        context=OperationContext(
            operation_id="process-prepared-retry-1",
            idempotency_key="publish-prepared-retry-1",
            request_digest=hashlib.sha256(_SAMPLE.encode("utf-8")).hexdigest(),
            fence_scope=data_source_id,
            fence_token=1,
            owner_id="worker-prepared-retry",
            lease_seconds=30,
        ),
        source=ArticleSource(
            content=_SAMPLE,
            descriptor=SourceDescriptor(
                data_source_id=data_source_id,
                source_id=source_id,
                source_type="article",
                title="Acme",
            ),
        ),
        extraction_options=ExtractionOptions(contract="minimal"),
    )

    async with DataEngine(
        _config(tmp_path),
        data_source_id=data_source_id,
    ) as engine:
        adapter = engine._extract_adapter
        original_prepare = adapter.prepare_generation
        prepare_calls = 0

        async def _count_prepare(target, options, *, on_progress=None, **kwargs):
            nonlocal prepare_calls
            prepare_calls += 1
            return await original_prepare(target, options, on_progress=on_progress, **kwargs)

        monkeypatch.setattr(adapter, "prepare_generation", _count_prepare)

        extractor = adapter.extractor
        original_commit = extractor.commit_prepared

        async def _fail_commit_once(events, config, *, stats=None):
            del events, config, stats
            raise RuntimeError("simulated database outage after LLM preparation")

        monkeypatch.setattr(extractor, "commit_prepared", _fail_commit_once)
        failed = await engine.process_source(request)

        assert failed.status == "failed"
        assert failed.checkpoint == "extract_prepared"
        assert failed.retryable is True
        assert prepare_calls == 1

        monkeypatch.setattr(extractor, "commit_prepared", original_commit)
        succeeded = await engine.process_source(request)

        assert succeeded.status == "succeeded"
        assert succeeded.checkpoint == "ready"
        assert succeeded.attempts == 2
        assert prepare_calls == 1


# (取消发生在哪个检查点提交前, 取消后应停留的检查点, 两次运行合计的解析次数,
#  两次运行合计的抽取准备次数)。已提交阶段不得重跑，未提交阶段重跑一次是这个窗口
#  的应有代价：parsed/extract_prepared 两例的计数为 2，正是「提交前被取消所以重做」。
_CANCEL_WINDOWS = (
    ("parsed", "accepted", 2, 1),
    ("chunked", "parsed", 1, 1),
    ("indexed", "chunked", 1, 1),
    ("extract_prepared", "indexed", 1, 2),
    ("extracted", "extract_prepared", 1, 1),
    ("ready", "extracted", 1, 1),
)


async def test_process_cancel_between_side_effect_and_checkpoint_recovers_exactly(
    stub_ai, monkeypatch, tmp_path, committed_receipt
) -> None:
    """硬超时取消落在「副作用已生效、检查点未提交」窗口后仍能精确恢复。

    平台适配器用 ``asyncio.timeout`` 包住整个 ``process_source``，取消可能正好落在
    某个阶段的外部副作用(写库、写向量、调模型)已经完成、而检查点还没提交的瞬间。
    真实超时落点不确定，所以这里在每个检查点提交前直接抛 ``CancelledError``，
    确定性地命中这个最坏窗口，逐一验证六个检查点：

        1. 取消向外传播，同时保存可恢复状态并释放租约；
    2. 持久状态停在上一个检查点，没有出现「副作用已生效但状态前进了」；
        3. 取消释放租约后用同一 ``operation_id`` 重放，恢复到与无取消时一致的终态；
    4. 重放不重复副作用，落库数据全部属于清单里的活跃代。
    """
    from sqlalchemy import select

    from aimlab.sag.db import SAGSourceManifest, SourceChunk, SourceEvent

    for index, (
        cancelled_target,
        surviving_checkpoint,
        expected_parses,
        expected_prepares,
    ) in enumerate(_CANCEL_WINDOWS):
        data_source_id = f"cancel-{cancelled_target}-{index}"
        source_id = f"source-{cancelled_target}-{index}"
        request = ProcessSourceRequest(
            context=OperationContext(
                operation_id=f"process-cancel-{cancelled_target}",
                idempotency_key=f"publish-cancel-{cancelled_target}",
                request_digest=hashlib.sha256(_SAMPLE.encode("utf-8")).hexdigest(),
                fence_scope=data_source_id,
                fence_token=1,
                owner_id="worker-cancelled",
                lease_seconds=30,
            ),
            source=ArticleSource(
                content=_SAMPLE,
                descriptor=SourceDescriptor(
                    data_source_id=data_source_id,
                    source_id=source_id,
                    source_type="article",
                    title="Acme",
                ),
            ),
            extraction_options=ExtractionOptions(contract="minimal"),
        )

        async with DataEngine(
            _config(tmp_path / cancelled_target),
            data_source_id=data_source_id,
        ) as engine:
            store = engine._operations()
            original_checkpoint = store.checkpoint
            original_complete = store.complete_process
            cancels = 0

            # 跨两次运行统计阶段执行次数：已提交的阶段不允许重跑，否则「精确恢复」
            # 只是「最终成功」，昂贵的解析和模型抽取会被白白重复。
            parses = 0
            prepares = 0
            original_parse = engine.parse
            original_prepare = engine._extract_adapter.prepare_generation

            async def _counted_parse(*args, _inner=original_parse, **kwargs):
                nonlocal parses
                parses += 1
                return await _inner(*args, **kwargs)

            async def _counted_prepare(*args, _inner=original_prepare, **kwargs):
                nonlocal prepares
                prepares += 1
                return await _inner(*args, **kwargs)

            monkeypatch.setattr(engine, "parse", _counted_parse)
            monkeypatch.setattr(engine._extract_adapter, "prepare_generation", _counted_prepare)

            async def _cancel_before_checkpoint(
                checkpoint_request,
                checkpoint,
                work_payload,
                *,
                _target=cancelled_target,
                _inner=original_checkpoint,
                **kwargs,
            ):
                nonlocal cancels
                if checkpoint.value == _target:
                    cancels += 1
                    raise asyncio.CancelledError
                return await _inner(checkpoint_request, checkpoint, work_payload, **kwargs)

            async def _cancel_before_complete(complete_request, **kwargs):
                nonlocal cancels
                cancels += 1
                raise asyncio.CancelledError

            if cancelled_target == "ready":
                monkeypatch.setattr(store, "complete_process", _cancel_before_complete)
            else:
                monkeypatch.setattr(store, "checkpoint", _cancel_before_checkpoint)

            with pytest.raises(asyncio.CancelledError):
                await engine.process_source(request)
            assert cancels == 1

            cancelled_state = await engine.get_operation_status(request.context.operation_id)
            assert cancelled_state is not None
            assert cancelled_state.checkpoint == surviving_checkpoint, (
                f"target={cancelled_target} 取消后状态应停在 {surviving_checkpoint}"
            )
            assert cancelled_state.status == "failed"
            assert cancelled_state.retryable is True
            assert cancelled_state.failure_code == "cancelled"
            assert cancelled_state.attempts == 1

            monkeypatch.setattr(store, "checkpoint", original_checkpoint)
            monkeypatch.setattr(store, "complete_process", original_complete)
            expired = await engine.get_operation_status(request.context.operation_id)
            assert expired is not None
            assert expired.status == "failed"
            assert expired.retryable is True

            recovered = await engine.process_source(request)
            assert recovered.status == "succeeded", (
                cancelled_target,
                recovered.failure_code,
                recovered.failure_message,
                recovered.checkpoint,
            )
            assert recovered.checkpoint == "ready"
            assert recovered.attempts == 2
            assert recovered.result is not None
            assert recovered.result["chunk_ref"]["chunk_ids"]
            assert recovered.result["event_ref"]["event_ids"]

            committed = await committed_receipt(engine, recovered)
            replay = await engine.process_source(request)
            assert replay == committed

            assert parses == expected_parses, (
                f"target={cancelled_target} 解析执行 {parses} 次，"
                f"应为 {expected_parses} 次(已提交阶段不得重跑)"
            )
            assert prepares == expected_prepares, (
                f"target={cancelled_target} 抽取准备执行 {prepares} 次，"
                f"应为 {expected_prepares} 次(已提交的模型输出必须复用)"
            )

            async with engine._session_factory() as session:
                manifest = await session.get(SAGSourceManifest, (data_source_id, source_id))
                chunk_generations = set(
                    (
                        await session.scalars(
                            select(SourceChunk.generation_id).where(
                                SourceChunk.data_source_id == data_source_id,
                                SourceChunk.source_id == source_id,
                            )
                        )
                    ).all()
                )
                event_generations = set(
                    (
                        await session.scalars(
                            select(SourceEvent.generation_id).where(
                                SourceEvent.data_source_id == data_source_id,
                                SourceEvent.source_id == source_id,
                            )
                        )
                    ).all()
                )
            assert manifest is not None
            assert manifest.status == "ready"
            assert manifest.active_generation_id == recovered.generation_id
            assert chunk_generations == {recovered.generation_id}, (
                f"target={cancelled_target} 重放后残留了非活跃代的分块"
            )
            assert event_generations == {recovered.generation_id}, (
                f"target={cancelled_target} 重放后残留了非活跃代的事件"
            )

            search = await engine.search(
                SearchRequest(
                    query="Acme Corp 融资",
                    scope=SearchScope(data_source_ids=(data_source_id,)),
                    options=SearchOptions(strategy="vector", top_k=50, return_type="chunk"),
                )
            )
            assert search.chunks, f"target={cancelled_target} 恢复后检索不到内容"


async def test_terminal_failed_generation_cleanup_survives_cleanup_outage(
    stub_ai, monkeypatch, tmp_path
) -> None:
    from sqlalchemy import func, select

    from aimlab.sag.db import SAGOperation, SourceChunk

    data_source_id = "77777777-7777-7777-7777-777777777777"
    source_id = "88888888-8888-8888-8888-888888888888"
    request = ProcessSourceRequest(
        context=OperationContext(
            operation_id="process-terminal-failure-1",
            idempotency_key="publish-terminal-failure-1",
            request_digest=hashlib.sha256(_SAMPLE.encode("utf-8")).hexdigest(),
            fence_scope=data_source_id,
            fence_token=1,
            owner_id="worker-terminal-failure",
            lease_seconds=30,
        ),
        source=ArticleSource(
            content=_SAMPLE,
            descriptor=SourceDescriptor(
                data_source_id=data_source_id,
                source_id=source_id,
                source_type="article",
                title="Acme",
            ),
        ),
        extraction_options=ExtractionOptions(contract="minimal"),
    )

    async with DataEngine(
        _config(tmp_path),
        data_source_id=data_source_id,
    ) as engine:

        async def _reject_prepared_extraction(target, options, *, on_progress=None, **kwargs):
            del target, options, on_progress, kwargs
            raise StageInputError(
                "simulated permanent extraction rejection",
                stage="extract",
                code="invalid_extraction_contract",
                retryable=False,
            )

        monkeypatch.setattr(
            engine._extract_adapter,
            "prepare_generation",
            _reject_prepared_extraction,
        )
        vector_store = engine._repositories.source_chunks.vector_store
        original_delete = vector_store.delete

        async def _fail_cleanup(index, record_ids):
            del index, record_ids
            raise RuntimeError("simulated cleanup storage outage")

        monkeypatch.setattr(vector_store, "delete", _fail_cleanup)
        failed = await engine.process_source(request)

        assert failed.status == "failed"
        assert failed.retryable is False
        assert failed.checkpoint == "indexed"
        assert failed.cleanup_pending is True
        assert failed.cleanup_error == "generation cleanup failed: RuntimeError"
        generation_id = failed.generation_id
        assert generation_id is not None
        async with engine._session_factory() as session:
            remaining = int(
                await session.scalar(
                    select(func.count(SourceChunk.id)).where(
                        SourceChunk.generation_id == generation_id
                    )
                )
                or 0
            )
            operation = await session.get(SAGOperation, request.context.operation_id)
        assert remaining > 0
        assert operation is not None and operation.work_payload is not None

        monkeypatch.setattr(vector_store, "delete", original_delete)
        assert await engine.reconcile_source(source_id) == ()
        reconciled = await engine.get_operation_status(request.context.operation_id)
        assert reconciled is not None and reconciled.cleanup_pending is False
        async with engine._session_factory() as session:
            remaining = int(
                await session.scalar(
                    select(func.count(SourceChunk.id)).where(
                        SourceChunk.generation_id == generation_id
                    )
                )
                or 0
            )
            operation = await session.get(SAGOperation, request.context.operation_id)
        assert remaining == 0
        assert operation is not None and operation.work_payload is None


async def test_offline_ingest_then_vector_search(stub_ai, tmp_path) -> None:
    """ingest → search(vector):证明 load→LanceDB→向量检索全链路(纯向量,无需 LLM)。"""
    doc = _sample_file(tmp_path)
    async with DataEngine(_config(tmp_path)) as engine:
        ing = await engine.ingest(doc)
        assert ing.chunk_ids
        assert ing.data_source_id

        res = await engine.search(
            SearchRequest(
                query="Acme 融资",
                scope=SearchScope(
                    data_source_ids=(ing.data_source_id,), source_ids=(ing.source_id,)
                ),
                options=SearchOptions(strategy="vector", top_k=5, return_type="chunk"),
            )
        )
        assert res.query == "Acme 融资"
        assert res.chunks  # 向量检索召回了 chunk


async def test_search_provider_failure_emits_bounded_dependency_event(
    stub_ai,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[EngineEvent] = []
    doc = _sample_file(tmp_path)
    async with DataEngine(_config(tmp_path), observer=observed.append) as engine:
        indexed = await engine.ingest(doc)

        async def provider_unavailable(_request: SearchRequest):
            raise StorageError("provider secret and tenant-id-must-not-leak")

        monkeypatch.setattr(engine._search_adapter, "search", provider_unavailable)
        with pytest.raises(SearchStageError, match="搜索失败"):
            await engine.search(
                SearchRequest(
                    query="Acme 融资",
                    scope=SearchScope(
                        data_source_ids=(indexed.data_source_id,),
                        source_ids=(indexed.source_id,),
                    ),
                    options=SearchOptions(strategy="vector", top_k=5, return_type="chunk"),
                )
            )

    search_events = [event for event in observed if isinstance(event, SearchEvent)]
    assert len(search_events) == 1
    assert search_events[0].outcome == "dependency_unavailable"
    assert search_events[0].result_count == 0
    assert "secret" not in repr(search_events[0])
    assert "tenant-id" not in repr(search_events[0])


async def test_search_rejects_out_of_scope_backend_hits_before_return_or_snapshot(
    stub_ai,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy import func, select

    from aimlab.sag.db import SAGSearchSession

    namespace = "11111111-2222-3333-4444-555555555555"
    request = SearchRequest(
        query="authorized query",
        scope=SearchScope(data_source_ids=(namespace,), source_ids=("source-allowed",)),
        options=SearchOptions(strategy="vector", top_k=5, return_type="chunk"),
    )

    async with DataEngine(_config(tmp_path), data_source_id=namespace) as engine:

        async def wrong_namespace(_request: SearchRequest) -> SearchResult:
            return SearchResult(
                query="authorized query",
                original_query="authorized query",
                chunks=(
                    SearchHit(
                        id="secret-chunk",
                        source_id="source-secret",
                        data_source_id="99999999-9999-9999-9999-999999999999",
                        content="must not escape",
                        score=1.0,
                    ),
                ),
            )

        monkeypatch.setattr(engine._search_adapter, "search", wrong_namespace)
        for operation in (
            engine.search(request),
            engine.search_page(SearchPageRequest(request=request, page_size=1)),
            engine.run(PipelinePlan(search=SearchStep(request=request))),
        ):
            with pytest.raises(SearchStageError) as caught:
                await operation
            assert caught.value.code == "search_scope_violation"

        async with engine._session_factory() as session:
            snapshots = int(
                await session.scalar(select(func.count(SAGSearchSession.session_id))) or 0
            )
        assert snapshots == 0

        async def wrong_source(_request: SearchRequest) -> SearchResult:
            return SearchResult(
                query="authorized query",
                original_query="authorized query",
                chunks=(
                    SearchHit(
                        id="other-source-chunk",
                        source_id="source-other",
                        data_source_id=namespace,
                        content="must not escape source filter",
                        score=1.0,
                    ),
                ),
            )

        monkeypatch.setattr(engine._search_adapter, "search", wrong_source)
        with pytest.raises(SearchStageError) as caught:
            await engine.search(request)
        assert caught.value.code == "search_scope_violation"

        async def rank_only(_request: SearchRequest) -> SearchResult:
            return SearchResult(
                query="authorized query",
                original_query="authorized query",
                chunks=(
                    SearchHit(
                        id="ranked-second",
                        source_id="source-allowed",
                        data_source_id=namespace,
                        content="the model ranked this result first",
                    ),
                    SearchHit(
                        id="ranked-first",
                        source_id="source-allowed",
                        data_source_id=namespace,
                        content="the model ranked this result second",
                    ),
                ),
            )

        monkeypatch.setattr(engine._search_adapter, "search", rank_only)
        rank_only_result = await engine.search(request)
        assert [hit.id for hit in rank_only_result.chunks] == [
            "ranked-second",
            "ranked-first",
        ]
        assert [hit.score for hit in rank_only_result.chunks] == [None, None]

        async def non_finite_score(_request: SearchRequest) -> SearchResult:
            return SearchResult(
                query="authorized query",
                original_query="authorized query",
                chunks=(
                    SearchHit(
                        id="invalid-score",
                        source_id="source-allowed",
                        data_source_id=namespace,
                        content="non-finite scores remain invalid",
                        score=float("nan"),
                    ),
                ),
            )

        monkeypatch.setattr(engine._search_adapter, "search", non_finite_score)
        with pytest.raises(SearchStageError) as caught:
            await engine.search(request)
        assert caught.value.code == "search_result_contract_violation"

        async def wrong_shape(_request: SearchRequest) -> SearchResult:
            return SearchResult(
                query="authorized query",
                original_query="authorized query",
                events=(
                    SearchHit(
                        id="event-in-a-chunk-request",
                        source_id="source-allowed",
                        data_source_id=namespace,
                        content="wrong result collection",
                        score=1.0,
                    ),
                ),
            )

        monkeypatch.setattr(engine._search_adapter, "search", wrong_shape)
        with pytest.raises(SearchStageError) as caught:
            await engine.search(request)
        assert caught.value.code == "search_result_contract_violation"

        async def wrong_graph(_request: SearchRequest) -> SearchResult:
            return SearchResult(
                query="authorized query",
                original_query="authorized query",
                chunks=(
                    SearchHit(
                        id="allowed-chunk",
                        source_id="source-allowed",
                        data_source_id=namespace,
                        content="allowed",
                        score=1.0,
                    ),
                ),
                graph=SearchGraph(
                    nodes=(
                        GraphNode(
                            id="secret-node",
                            type="chunk",
                            chunk_id="secret-node",
                            content="must not escape through graph output",
                            metadata={
                                "data_source_id": "99999999-9999-9999-9999-999999999999",
                                "source_id": "source-secret",
                            },
                        ),
                    )
                ),
            )

        monkeypatch.setattr(engine._search_adapter, "search", wrong_graph)
        with pytest.raises(SearchStageError) as caught:
            await engine.search(request)
        assert caught.value.code == "search_scope_violation"

        async def valid_page(_request: SearchRequest) -> SearchResult:
            return SearchResult(
                query="authorized query",
                original_query="authorized query",
                chunks=tuple(
                    SearchHit(
                        id=f"allowed-{index}",
                        source_id="source-allowed",
                        data_source_id=namespace,
                        content=f"allowed {index}",
                        score=1.0 - index / 10,
                    )
                    for index in range(2)
                ),
            )

        monkeypatch.setattr(engine._search_adapter, "search", valid_page)
        first = await engine.search_page(SearchPageRequest(request=request, page_size=1))
        assert first.next_cursor is not None
        tampered = SearchResult(
            query="authorized query",
            original_query="authorized query",
            chunks=(
                SearchHit(
                    id="tampered-prefix",
                    source_id="source-allowed",
                    data_source_id=namespace,
                    content="first page remains in scope",
                    score=0.9,
                ),
                SearchHit(
                    id="tampered-secret",
                    source_id="source-secret",
                    data_source_id="99999999-9999-9999-9999-999999999999",
                    content="tampered snapshot must not escape",
                    score=1.0,
                ),
            ),
        )
        async with engine._session_factory() as session:
            snapshot = await session.get(SAGSearchSession, first.session_id)
            assert snapshot is not None
            snapshot.result_payload = tampered.model_dump(mode="json")
            snapshot.result_kind = "chunks"
            await session.commit()
        with pytest.raises(SearchStageError) as caught:
            await engine.search_page(
                SearchPageRequest(cursor=first.next_cursor, cursor_request=request)
            )
        assert caught.value.code == "search_scope_violation"


async def test_stable_search_pages_are_replayable_and_tamper_evident(stub_ai, tmp_path) -> None:
    content = "\n\n".join(
        f"# Section {index}\nAcme fact number {index} with enough repeated context for chunking."
        for index in range(12)
    )
    descriptor = SourceDescriptor(
        data_source_id="33333333-3333-3333-3333-333333333333",
        source_id="44444444-4444-4444-4444-444444444444",
        source_type="article",
        title="Paged Acme",
    )
    observed: list[EngineEvent] = []
    async with DataEngine(
        _config(tmp_path),
        data_source_id=descriptor.data_source_id,
        observer=observed.append,
    ) as engine:
        indexed = await engine.ingest(
            ArticleSource(content=content, descriptor=descriptor),
            chunk_options=ChunkOptions(max_tokens=32),
        )
        assert indexed.chunk_count >= 3
        request = SearchRequest(
            query="Acme fact",
            scope=SearchScope(
                data_source_ids=(descriptor.data_source_id,),
                source_ids=(descriptor.source_id,),
            ),
            options=SearchOptions(strategy="vector", top_k=20, return_type="chunk"),
        )
        first = await engine.search_page(
            SearchPageRequest(request=request, page_size=2, ttl_seconds=60)
        )
        assert len(first.result.chunks) == 2
        assert first.next_cursor is not None
        second = await engine.search_page(
            SearchPageRequest(cursor=first.next_cursor, cursor_request=request)
        )
        replay = await engine.search_page(
            SearchPageRequest(cursor=first.next_cursor, cursor_request=request)
        )
        assert replay == second
        assert {item.id for item in first.result.chunks}.isdisjoint(
            item.id for item in second.result.chunks
        )
        replacement = "0" if first.next_cursor[-1] != "0" else "1"
        tampered = first.next_cursor[:-1] + replacement
        with pytest.raises(CursorInvalidError, match="cursor"):
            await engine.search_page(SearchPageRequest(cursor=tampered, cursor_request=request))
        with pytest.raises(CursorInvalidError, match="request"):
            await engine.search_page(
                SearchPageRequest(
                    cursor=first.next_cursor,
                    cursor_request=request.model_copy(update={"query": "a different query"}),
                )
            )
        async with engine._session_factory() as session:
            session.add(
                SAGDataSourceManifest(
                    data_source_id=descriptor.data_source_id,
                    revision=1,
                    active=True,
                )
            )
            await session.commit()
        with pytest.raises(CursorExpiredError, match="scope changed"):
            await engine.search_page(
                SearchPageRequest(cursor=first.next_cursor, cursor_request=request)
            )

    search_events = [event for event in observed if isinstance(event, SearchEvent)]
    assert [event.outcome for event in search_events] == [
        "succeeded",
        "succeeded",
        "succeeded",
        "cursor_invalid",
        "cursor_invalid",
        "cursor_expired",
    ]
    assert all(event.strategy == "vector" for event in search_events)
    assert all(event.paged for event in search_events)
    assert search_events[0].resumed is False
    assert all(event.resumed for event in search_events[1:])
    assert not {
        "query",
        "cursor",
        "data_source_id",
        "source_id",
        "operation_id",
    } & set(SearchEvent.model_fields)


async def test_durable_source_and_namespace_delete_are_replayable(
    stub_ai,
    monkeypatch,
    tmp_path,
    committed_receipt,
) -> None:
    monkeypatch.setattr(operation_store_module, "_DELETE_BATCH_SIZE", 1)
    data_source_id = "55555555-5555-5555-5555-555555555555"
    source_id = "66666666-6666-6666-6666-666666666666"
    descriptor = SourceDescriptor(
        data_source_id=data_source_id,
        source_id=source_id,
        source_type="article",
        title="Delete me",
    )
    operation_events: list[OperationEvent] = []
    async with DataEngine(
        _config(tmp_path),
        data_source_id=data_source_id,
        observer=lambda event: (
            operation_events.append(event) if isinstance(event, OperationEvent) else None
        ),
    ) as engine:
        indexed = await engine.ingest(
            ArticleSource(content=_SAMPLE * 8, descriptor=descriptor),
            chunk_options=ChunkOptions(max_tokens=32),
        )
        assert indexed.chunk_count > 1
        source_delete = DeleteSourceRequest(
            context=OperationContext(
                operation_id="delete-source-operation",
                idempotency_key="delete-source-once",
                request_digest=hashlib.sha256(b"delete-source").hexdigest(),
                fence_scope=data_source_id,
                fence_token=1,
                owner_id="delete-worker",
                lease_seconds=30,
            ),
            data_source_id=data_source_id,
            source_id=source_id,
        )
        deleted = await engine.delete_source(source_delete)
        committed = await committed_receipt(engine, deleted)
        replay = await engine.delete_source(source_delete)
        assert deleted.status == "succeeded"
        assert deleted.result is not None
        assert deleted.result["existed"] is True
        assert deleted.result["deleted_chunks"] == indexed.chunk_count
        assert replay == committed
        assert await engine.read_chunk(source_id, indexed.chunk_ids[0]) is None

        namespace_delete = DeleteDataSourceRequest(
            context=OperationContext(
                operation_id="delete-namespace-operation",
                idempotency_key="delete-namespace-once",
                request_digest=hashlib.sha256(b"delete-namespace").hexdigest(),
                fence_scope=data_source_id,
                fence_token=2,
                owner_id="delete-worker-2",
                lease_seconds=30,
            ),
            data_source_id=data_source_id,
        )
        namespace_result = await engine.delete_data_source(namespace_delete)
        assert namespace_result.status == "succeeded"
        assert namespace_result.result is not None
        assert namespace_result.result["target"] == "data_source"
        committed = await committed_receipt(engine, namespace_result)
        assert await engine.delete_data_source(namespace_delete) == committed
        with pytest.raises(StaleFenceError):
            await engine.delete_source(source_delete)

        completed_types = [
            event.operation_type for event in operation_events if event.kind == "completed"
        ]
        assert completed_types == ["delete_source", "delete_data_source"]
        assert {event.checkpoint for event in operation_events if event.kind == "checkpoint"} >= {
            "delete_hidden",
            "vectors_deleted",
            "relations_deleted",
            "ready",
        }


async def test_batched_delete_retries_after_vector_failure_without_losing_relations(
    stub_ai,
    monkeypatch,
    tmp_path,
) -> None:
    from aimlab.sag.core.adapters import BulkResult, FailedItem
    from aimlab.sag.db import SAGOperation

    monkeypatch.setattr(operation_store_module, "_DELETE_BATCH_SIZE", 1)
    data_source_id = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
    source_id = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"
    descriptor = SourceDescriptor(
        data_source_id=data_source_id,
        source_id=source_id,
        source_type="article",
        title="Retry delete",
    )
    request = DeleteSourceRequest(
        context=OperationContext(
            operation_id="retry-batched-delete",
            idempotency_key="retry-batched-delete-once",
            request_digest=hashlib.sha256(b"retry-batched-delete").hexdigest(),
            fence_scope=data_source_id,
            fence_token=1,
            owner_id="delete-worker",
            lease_seconds=30,
        ),
        data_source_id=data_source_id,
        source_id=source_id,
    )

    async with DataEngine(_config(tmp_path), data_source_id=data_source_id) as engine:
        indexed = await engine.ingest(
            ArticleSource(content=_SAMPLE * 8, descriptor=descriptor),
            chunk_options=ChunkOptions(max_tokens=32),
        )
        assert indexed.chunk_count > 1
        vector_store = engine._repositories.source_chunks.vector_store
        original_delete = vector_store.delete
        failed_once = False

        async def fail_first_delete(collection, record_ids):
            nonlocal failed_once
            ids = tuple(str(item) for item in record_ids)
            if ids and not failed_once:
                failed_once = True
                return BulkResult(failed_items=(FailedItem(ids[0], "temporary"),))
            return await original_delete(collection, ids)

        monkeypatch.setattr(vector_store, "delete", fail_first_delete)
        failed = await engine.delete_source(request)
        assert failed.status == "failed"
        assert failed.retryable is True
        assert failed.checkpoint == "delete_hidden"
        async with engine._session_factory() as session:
            durable = await session.get(SAGOperation, request.context.operation_id)
            assert durable is not None
            assert set(durable.work_payload or {}) == {
                "existed",
                "deleted_chunks",
                "deleted_events",
                "deleted_associations",
                "deleted_entities",
            }

        completed = await engine.delete_source(request)
        assert completed.status == "succeeded"
        assert completed.result is not None
        assert completed.result["deleted_chunks"] == indexed.chunk_count
        assert await engine.read_chunk(source_id, indexed.chunk_ids[0]) is None


async def test_source_delete_cannot_remove_another_namespace_source(stub_ai, tmp_path) -> None:
    namespace_a = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    namespace_b = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    source_b = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    config = _config(tmp_path)

    async with DataEngine(config, data_source_id=namespace_b) as engine_b:
        indexed = await engine_b.ingest(
            ArticleSource(
                content=_SAMPLE,
                descriptor=SourceDescriptor(
                    data_source_id=namespace_b,
                    source_id=source_b,
                    source_type="article",
                    title="Namespace B",
                ),
            )
        )

    async with DataEngine(config, data_source_id=namespace_a) as engine_a:
        result = await engine_a.delete_source(
            DeleteSourceRequest(
                context=OperationContext(
                    operation_id="cross-namespace-delete",
                    idempotency_key="cross-namespace-delete-once",
                    request_digest=hashlib.sha256(b"cross-namespace-delete").hexdigest(),
                    fence_scope=namespace_a,
                    fence_token=1,
                    owner_id="delete-worker-a",
                    lease_seconds=30,
                ),
                data_source_id=namespace_a,
                source_id=source_b,
            )
        )
        assert result.status == "succeeded"
        assert result.result is not None
        assert result.result["existed"] is False

    async with DataEngine(config, data_source_id=namespace_b) as engine_b:
        assert await engine_b.read_chunk(source_b, indexed.chunk_ids[0]) is not None


async def test_unknown_embedding_dimensions_are_inferred_from_first_vector_write(
    stub_ai, tmp_path
) -> None:
    async with DataEngine(_config(tmp_path, dimensions=None)) as engine:
        assert await engine._resources.vector.schema_object_names() == frozenset()

        ing = await engine.ingest(_sample_file(tmp_path))
        await engine._resources.vector.validate_schema_object("source_chunks", _DIM)
        res = await engine.search(
            SearchRequest(
                query="Acme 融资",
                scope=SearchScope(data_source_ids=(ing.data_source_id,)),
                options=SearchOptions(strategy="vector", return_type="chunk"),
            )
        )

        assert res.chunks


async def test_vector_search_applies_chunk_source_type_and_time_scope_before_recall(
    stub_ai, tmp_path
) -> None:
    from sqlalchemy import update

    from aimlab.sag.db import SourceEvent

    async with DataEngine(_config(tmp_path)) as engine:
        ing = await engine.ingest(_sample_file(tmp_path))
        await engine.extract(ing, ExtractionOptions(contract="minimal"))
        async with engine._session_factory() as session:
            await session.execute(
                update(SourceEvent)
                .where(SourceEvent.source_id == ing.source_id)
                .values(
                    start_time=datetime(2026, 1, 10),
                    end_time=datetime(2026, 1, 11),
                )
            )
            await session.commit()

        async def scoped_search(scope: SearchScope):
            return await engine.search(
                SearchRequest(
                    query="Acme 融资",
                    scope=scope,
                    options=SearchOptions(strategy="vector", return_type="chunk"),
                )
            )

        matching = await scoped_search(
            SearchScope(
                data_source_ids=(ing.data_source_id,),
                source_types=("article",),
                start_time=datetime(2026, 1, 1, tzinfo=UTC),
                end_time=datetime(2026, 1, 31, tzinfo=UTC),
            )
        )
        wrong_type = await scoped_search(
            SearchScope(
                data_source_ids=(ing.data_source_id,),
                source_types=("chat",),
            )
        )
        wrong_time = await scoped_search(
            SearchScope(
                data_source_ids=(ing.data_source_id,),
                start_time=datetime(2026, 2, 1, tzinfo=UTC),
                end_time=datetime(2026, 2, 28, tzinfo=UTC),
            )
        )

        assert matching.chunks
        assert wrong_type.chunks == ()
        assert wrong_time.chunks == ()


async def test_lite_ingest_writes_saas_chunk_shape_without_embedding(tmp_path) -> None:
    """lite/SAAS 仍写 source_chunks 元数据，但不生成 chunk embedding。"""
    async with DataEngine(
        _config(tmp_path, storage_mode="lite", dimensions=None),
        health_check=False,
    ) as engine:
        ing = await engine.ingest(_sample_file(tmp_path))
        records = await engine._resources.vector.get_many("source_chunks", list(ing.chunk_ids))
        assert records
        assert all(record.vectors == {} for record in records)
        raw_store = engine._resources.vector.inner._raw()
        table = await raw_store._open_table("source_chunks")
        rows = await table.query().select(["heading_vector", "content_vector"]).to_list()
        assert all(row["heading_vector"] is None for row in rows)
        assert all(row["content_vector"] is None for row in rows)
        assert {
            "entity_vectors",
            "event_entity_vectors",
            "source_chunks",
        } == set(await engine._resources.vector.schema_object_names())
        with pytest.raises(StageInputError) as caught:
            await engine.search(
                SearchRequest(
                    query="Acme 融资",
                    scope=SearchScope(data_source_ids=(ing.data_source_id,)),
                    options=SearchOptions(strategy="vector", return_type="chunk"),
                )
            )
        assert caught.value.code == "search_strategy_unavailable_in_storage_mode"


async def test_lite_unknown_dimensions_are_inferred_for_event_vectors(stub_ai, tmp_path) -> None:
    event_dimensions = 256

    class LiteEmbeddingClient:
        async def generate(self, text: str) -> list[float]:
            return _fake_vec(text, event_dimensions)

        async def batch_generate(self, texts: list[str]) -> list[list[float]]:
            return [_fake_vec(text, event_dimensions) for text in texts]

    async def get_lite_embedding(self):
        del self
        return LiteEmbeddingClient()

    stub_ai.setattr(
        "aimlab.sag.core.adapters.defaults.OpenAIEmbeddingAdapter._get",
        get_lite_embedding,
        raising=True,
    )
    async with DataEngine(
        _config(tmp_path, storage_mode="lite", dimensions=None),
        health_check=False,
    ) as engine:
        ing = await engine.ingest(_sample_file(tmp_path))
        await engine.extract(ing, ExtractionOptions(contract="minimal"))

        await engine._resources.vector.validate_schema_object(
            "event_vectors_wide",
            event_dimensions,
        )
        await engine._resources.vector.validate_schema_object(
            "event_entity_vectors",
            128,
        )


class _TrackingEmbeddingClient:
    """记录 batch_generate 的并发峰值，用于验证批间并发契约。"""

    def __init__(self, *, hold_seconds: float = 0.0) -> None:
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self._hold_seconds = hold_seconds

    async def batch_generate(self, texts: list[str]) -> list[list[float]]:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.calls += 1
        try:
            if self._hold_seconds:
                await asyncio.sleep(self._hold_seconds)
            else:
                await asyncio.sleep(0)
            return [_fake_vec(text) for text in texts]
        finally:
            self.active -= 1

    async def generate(self, text: str) -> list[float]:
        return _fake_vec(text)


def _install_tracking_embedding(stub_ai, embedding: _TrackingEmbeddingClient) -> None:
    async def get_tracking_embedding(self):
        del self
        return embedding

    stub_ai.setattr(
        "aimlab.sag.core.adapters.defaults.OpenAIEmbeddingAdapter._get",
        get_tracking_embedding,
        raising=True,
    )


async def test_index_embedding_batches_run_concurrently_capped_by_governor(
    stub_ai, tmp_path
) -> None:
    """索引阶段的 embedding 批并发执行，且并发峰值被 embedding_concurrency 封顶。

    批间并发是单文档吞吐的关键；上限必须来自 governor 配置，否则批任务会在
    governor 信号量上排队，超过 acquire 超时后被误判为资源耗尽。
    """
    from aimlab.sag.config import RuntimeLimits

    embedding = _TrackingEmbeddingClient(hold_seconds=0.02)
    _install_tracking_embedding(stub_ai, embedding)

    # 拼一份足够长的文档：批数必须明显多于并发上限，封顶断言才有区分度。
    long_doc = tmp_path / "long_article.md"
    long_doc.write_text(
        "\n\n".join(f"## 第 {index} 节\n\n{_SAMPLE}" for index in range(6)),
        encoding="utf-8",
    )

    config = _config(tmp_path).model_copy(
        update={"runtime_limits": RuntimeLimits(embedding_concurrency=2)}
    )
    async with DataEngine(config) as engine:
        chunks = await engine.ingest(
            str(long_doc),
            max_tokens=32,
            index_options=IndexOptions(embedding_batch_size=1),
        )

    assert len(chunks.chunk_ids) >= 4
    assert embedding.calls >= 4
    assert embedding.max_active >= 2, "批间应当并发执行"
    assert embedding.max_active <= 2, "并发峰值必须被 embedding_concurrency 封顶"


async def test_index_embedding_batches_stay_sequential_when_concurrency_is_one(
    stub_ai, tmp_path
) -> None:
    """embedding_concurrency=1 时保持严格串行——需要温和请求节奏的部署以配置还原旧行为。"""
    from aimlab.sag.config import RuntimeLimits

    embedding = _TrackingEmbeddingClient()
    _install_tracking_embedding(stub_ai, embedding)

    config = _config(tmp_path).model_copy(
        update={"runtime_limits": RuntimeLimits(embedding_concurrency=1)}
    )
    async with DataEngine(config) as engine:
        chunks = await engine.ingest(
            _sample_file(tmp_path),
            max_tokens=32,
            index_options=IndexOptions(embedding_batch_size=1),
        )

    assert len(chunks.chunk_ids) >= 2
    assert embedding.calls >= 2
    assert embedding.max_active == 1


async def test_offline_full_pipeline_ingest_extract_search(stub_ai, tmp_path) -> None:
    """ingest → extract → production search:证明含事件抽取和范围图输出的完整链路。

    检索用 ``pruned_expand_rff`` 策略(实体/事件向量召回 + 关系 JOIN,检索期不调 LLM)；
    生产 Profile 的检索期 LLM 查询理解留给真机 e2e。"""
    doc = _sample_file(tmp_path)
    async with DataEngine(_config(tmp_path)) as engine:
        ing = await engine.ingest(doc)
        assert ing.chunk_ids

        ext = await engine.extract(ing, ExtractionOptions(contract="minimal"))
        assert ext.event_ids  # LLM 抽取出事件并落库

        # 实体图已 populate:默认实体类型已播种,in-set 实体(organization/person)被保留
        from sqlalchemy import func, select

        from aimlab.sag.db.models import Entity, EntityType

        async with engine._session_factory() as s:
            entity_count = (await s.execute(select(func.count()).select_from(Entity))).scalar()
            default_types = (
                await s.execute(
                    select(func.count())
                    .select_from(EntityType)
                    .where(EntityType.is_default.is_(True))
                )
            ).scalar()
        assert entity_count and entity_count > 0  # 实体真实落库(非全部被类型过滤丢弃)
        assert default_types == 10  # 默认实体类型已播种

        res = await engine.search(
            SearchRequest(
                query="谁领投了 Acme?",
                scope=SearchScope(
                    data_source_ids=(ing.data_source_id,),
                    source_ids=(ing.source_id,),
                ),
                options=SearchOptions(
                    strategy="pruned_expand_rff",
                    top_k=5,
                    return_type="event",
                    output=SearchOutputOptions(return_graph=True, return_paths=True),
                ),
            )
        )
        assert res.events
        assert res.graph is not None
        assert res.paths is not None


@pytest.mark.parametrize("strategy", ["vector", "pruned_expand_rff"])
async def test_search_time_scope_excludes_events_with_unknown_time(
    stub_ai, tmp_path, strategy
) -> None:
    """Unknown event times remain searchable only when no time bounds are supplied."""
    async with DataEngine(_config(tmp_path)) as engine:
        ing = await engine.ingest(_sample_file(tmp_path))
        ext = await engine.extract(ing, ExtractionOptions(contract="minimal"))
        events = await engine.load_events(ext)
        assert events
        assert all(event.start_time is None and event.end_time is None for event in events)

        scope = SearchScope(
            data_source_ids=(ing.data_source_id,),
            source_ids=(ing.source_id,),
        )
        options = SearchOptions(
            strategy=strategy,
            return_type="chunk" if strategy == "vector" else "event",
        )

        async def search(search_scope: SearchScope) -> SearchResult:
            return await engine.search(
                SearchRequest(query="Acme 融资", scope=search_scope, options=options)
            )

        unbounded = await search(scope)
        assert unbounded.chunks if strategy == "vector" else unbounded.events

        start = datetime(2026, 1, 1, tzinfo=UTC)
        end = datetime(2026, 1, 31, tzinfo=UTC)
        for bounds in (
            {"start_time": start},
            {"end_time": end},
            {"start_time": start, "end_time": end},
        ):
            bounded = await search(scope.model_copy(update=bounds))
            assert bounded.events == ()
            assert bounded.chunks == ()


async def test_offline_parent_summary_is_committed_with_children(stub_ai, tmp_path) -> None:
    doc = _sample_file(tmp_path)
    async with DataEngine(_config(tmp_path)) as engine:
        chunks = await engine.ingest(doc, max_tokens=32)
        assert len(chunks.chunk_ids) >= 2

        event_ref = await engine.extract(
            chunks,
            ExtractionOptions(
                enable_parent_summary=True,
                related_events={"enabled": False},
                contract="minimal",
            ),
        )

        assert len(event_ref.parent_event_ids) == 1
        events = await engine.load_events(event_ref)
        parent_id = event_ref.parent_event_ids[0]
        parent = next(event for event in events if event.id == parent_id)
        children = [event for event in events if event.parent_id == parent_id]
        assert parent.chunk_id is None
        assert parent.level == 0
        assert children
        assert all(child.level >= 1 for child in children)


async def test_chunk_retry_exhaustion_keeps_previous_source_snapshot(
    stub_ai, tmp_path, monkeypatch
) -> None:
    from sqlalchemy import select

    from aimlab.sag.core.ai.base import BaseLLMClient
    from aimlab.sag.db.models import SourceEvent

    document = (
        "# Atomic batch\n\n"
        + "Acme Corp completed a financing milestone and documented the result. " * 8
        + "\n\n## Failure marker\n\n"
        + "Acme Corp FAIL_CHUNK should remain isolated in this section."
    )
    path = tmp_path / "atomic.md"
    path.write_text(document, encoding="utf-8")

    async with DataEngine(_config(tmp_path)) as engine:
        chunks = await engine.ingest(str(path), max_tokens=32)
        assert len(chunks.chunk_ids) >= 2
        previous = await engine.extract(chunks, ExtractionOptions(contract="minimal"))
        previous_ids = set(previous.event_ids)
        assert previous_ids

        calls_for_failed_chunk = 0

        async def selective_failure(self, messages, response_schema=None, **kwargs):
            nonlocal calls_for_failed_chunk
            del self, response_schema, kwargs
            current_items_contain_marker = False
            for message in messages:
                try:
                    payload = json.loads(message.content)
                    current_items_contain_marker = any(
                        "FAIL_CHUNK" in item.get("content", "")
                        for item in payload.get("data", {}).get("items", [])
                    )
                except Exception:
                    continue
                if current_items_contain_marker:
                    break
            if current_items_contain_marker:
                calls_for_failed_chunk += 1
                invalid = {
                    **_CANNED_EXTRACTION,
                    "data": {
                        **_CANNED_EXTRACTION["data"],
                        "items": [
                            {
                                **_CANNED_EXTRACTION["data"]["items"][0],
                                "entities": [],
                            }
                        ],
                    },
                }
                return invalid
            return _CANNED_EXTRACTION

        monkeypatch.setattr(
            BaseLLMClient,
            "chat_with_schema",
            selective_failure,
            raising=True,
        )

        with pytest.raises(ExtractionBatchFailure) as caught:
            await engine.extract(chunks, ExtractionOptions(contract="minimal"))

        assert calls_for_failed_chunk == 6
        assert any(failure.attempts == 6 for failure in caught.value.failures)

        async with engine._session_factory() as session:
            active_ids = set(
                (
                    await session.execute(
                        select(SourceEvent.id).where(
                            SourceEvent.source_id == chunks.source_id,
                            SourceEvent.not_deleted(),
                        )
                    )
                ).scalars()
            )
        assert active_ids == previous_ids
        assert {
            record.id
            for record in await engine._repositories.events.vector_store.get_many(
                engine._repositories.events.INDEX_NAME,
                list(previous_ids),
            )
        } == previous_ids


async def test_index_sequential_retry_reuses_relations_and_replace_is_explicit(
    stub_ai, tmp_path
) -> None:
    doc = _sample_file(tmp_path)
    async with DataEngine(_config(tmp_path)) as engine:
        data_source_id = await engine._ensure_source()
        descriptor = SourceDescriptor(
            data_source_id=data_source_id,
            source_type="article",
            source_id="11111111-1111-1111-1111-111111111111",
            external_id="acme-article",
            title="Acme",
        )
        parsed = await engine.parse(FileSource(path=doc, descriptor=descriptor))
        chunks = await engine.chunk(parsed)
        first = await engine.index(chunks, descriptor)
        extracted = await engine.extract(first, ExtractionOptions(contract="minimal"))
        old_event_ids = list(extracted.event_ids)
        assert old_event_ids
        assert {
            record.id
            for record in await engine._repositories.events.vector_store.get_many(
                engine._repositories.events.INDEX_NAME, old_event_ids
            )
        } == set(old_event_ids)
        retried = await engine.index(chunks, descriptor)
        assert retried.chunk_ids == first.chunk_ids
        assert retried.client_key_to_chunk_id == first.client_key_to_chunk_id
        assert retried.stats["relation_reused"] is True

        changed_path = tmp_path / "changed.md"
        changed_path.write_text(_SAMPLE + "\nNew fact.", encoding="utf-8")
        changed = await engine.chunk(
            await engine.parse(FileSource(path=str(changed_path), descriptor=descriptor))
        )
        from aimlab.sag.pipeline import StalePipelineReferenceError

        with pytest.raises(StalePipelineReferenceError):
            await engine.index(changed, descriptor)
        replaced = await engine.index(
            changed,
            descriptor,
            IndexOptions(replace_policy=ReplacePolicy.REPLACE_CURRENT),
        )
        assert replaced.chunk_ids != first.chunk_ids
        assert (
            await engine._repositories.events.vector_store.get_many(
                engine._repositories.events.INDEX_NAME, old_event_ids
            )
            == []
        )

        from sqlalchemy import select

        from aimlab.sag.db import SourceEvent

        async with engine._session_factory() as session:
            statuses = list(
                (
                    await session.execute(
                        select(SourceEvent.status).where(SourceEvent.id.in_(old_event_ids))
                    )
                )
                .scalars()
                .all()
            )
        assert statuses == ["DELETED"] * len(old_event_ids)


async def test_index_rejects_reusing_a_source_id_in_another_data_source(stub_ai, tmp_path) -> None:
    from uuid import uuid4

    from aimlab.sag.db import DataSource
    from aimlab.sag.pipeline import StageInputError

    doc = _sample_file(tmp_path)
    async with DataEngine(_config(tmp_path)) as engine:
        first_data_source_id = await engine._ensure_source()
        source_id = "44444444-4444-4444-4444-444444444444"
        first_descriptor = SourceDescriptor(
            data_source_id=first_data_source_id,
            source_type="article",
            source_id=source_id,
            title="first",
        )
        first_chunks = await engine.chunk(
            await engine.parse(FileSource(path=doc, descriptor=first_descriptor))
        )
        await engine.index(first_chunks, first_descriptor)

        second_data_source_id = str(uuid4())
        async with engine._session_factory() as session:
            session.add(
                DataSource(
                    id=second_data_source_id,
                    name="second",
                    description="test",
                )
            )
            await session.commit()
        second_descriptor = first_descriptor.model_copy(
            update={"data_source_id": second_data_source_id}
        )
        second_chunks = await engine.chunk(
            await engine.parse(FileSource(path=doc, descriptor=second_descriptor))
        )

        with pytest.raises(StageInputError) as raised:
            await engine.index(second_chunks, second_descriptor)
        assert raised.value.code == "source_data_source_conflict"


async def test_index_vector_failure_restores_relations_and_vectors(
    stub_ai, tmp_path, monkeypatch
) -> None:
    from sqlalchemy import select

    from aimlab.sag.core.adapters import BulkResult, FailedItem
    from aimlab.sag.db import SourceChunk, SourceEvent
    from aimlab.sag.pipeline import IndexError as PipelineIndexError

    doc = _sample_file(tmp_path)
    async with DataEngine(_config(tmp_path)) as engine:
        original = SourceDescriptor(source_type="article", external_id="acme-article")
        initial = await engine.ingest(doc, descriptor=original)
        extracted = await engine.extract(initial, ExtractionOptions(contract="minimal"))
        old_chunk_ids = list(initial.chunk_ids)
        old_event_ids = list(extracted.event_ids)

        descriptor = SourceDescriptor(
            data_source_id=initial.data_source_id,
            source_type=initial.source_type,
            source_id=initial.source_id,
            external_id=original.external_id,
            title="changed",
        )
        changed_path = tmp_path / "rollback-changed.md"
        changed_path.write_text(_SAMPLE + "\nRollback target.", encoding="utf-8")
        changed = await engine.chunk(
            await engine.parse(FileSource(path=str(changed_path), descriptor=descriptor))
        )

        store = engine._repositories.source_chunks.vector_store
        original_delete = store.delete
        failed_once = False

        async def fail_old_chunk_delete_once(collection, ids):
            nonlocal failed_once
            if collection == engine._repositories.source_chunks.INDEX_NAME and not failed_once:
                failed_once = True
                return BulkResult(
                    failed_items=tuple(
                        FailedItem(str(item), "forced delete failure") for item in ids
                    )
                )
            return await original_delete(collection, ids)

        monkeypatch.setattr(store, "delete", fail_old_chunk_delete_once)
        with pytest.raises(PipelineIndexError) as raised:
            await engine.index(
                changed,
                descriptor,
                IndexOptions(replace_policy=ReplacePolicy.REPLACE_CURRENT),
            )
        assert raised.value.code == "index_rolled_back"

        async with engine._session_factory() as session:
            current_chunk_ids = list(
                (
                    await session.execute(
                        select(SourceChunk.id)
                        .where(SourceChunk.source_id == initial.source_id)
                        .order_by(SourceChunk.rank)
                    )
                )
                .scalars()
                .all()
            )
            active_event_ids = set(
                (
                    await session.execute(
                        select(SourceEvent.id).where(
                            SourceEvent.source_id == initial.source_id,
                            SourceEvent.not_deleted(),
                        )
                    )
                )
                .scalars()
                .all()
            )
        assert current_chunk_ids == old_chunk_ids
        assert active_event_ids == set(old_event_ids)
        assert {
            record.id
            for record in await store.get_many(
                engine._repositories.source_chunks.INDEX_NAME, old_chunk_ids
            )
        } == set(old_chunk_ids)
        assert {
            record.id
            for record in await store.get_many(
                engine._repositories.events.INDEX_NAME, old_event_ids
            )
        } == set(old_event_ids)


async def test_extract_vector_failure_is_explicit_and_restores_old_state(
    stub_ai, tmp_path, monkeypatch
) -> None:
    from sqlalchemy import func, select

    from aimlab.sag.core.adapters import BulkResult, FailedItem
    from aimlab.sag.core.ai.base import BaseLLMClient
    from aimlab.sag.db import Article, ArticleParseStatus, Entity, EventEntity, SourceEvent
    from aimlab.sag.pipeline import ExtractionError

    async with DataEngine(_config(tmp_path)) as engine:
        initial = await engine.ingest(_sample_file(tmp_path))
        first = await engine.extract(initial, ExtractionOptions(contract="minimal"))
        old_event_ids = list(first.event_ids)
        async with engine._session_factory() as session:
            old_entity_count = int(
                (await session.execute(select(func.count()).select_from(Entity))).scalar_one()
            )
            old_association_ids = list(
                (
                    await session.execute(
                        select(EventEntity.id).where(EventEntity.event_id.in_(old_event_ids))
                    )
                )
                .scalars()
                .all()
            )

        store = engine._repositories.events.vector_store
        original_upsert = store.upsert
        failures_remaining = 2  # bulk write plus its single-record fallback

        async def extract_transient_entity(self, messages, response_schema=None, **kwargs):
            del self, messages, response_schema, kwargs
            response = json.loads(json.dumps(_CANNED_EXTRACTION))
            response["data"]["items"][0]["entities"] = [
                {
                    "type": "organization",
                    "name": "Rollback Only Organization",
                    "description": "只属于失败批次",
                }
            ]
            return response

        async def fail_event_upserts(collection, records):
            nonlocal failures_remaining
            if collection == engine._repositories.events.INDEX_NAME and failures_remaining:
                failures_remaining -= 1
                return BulkResult(
                    failed_items=tuple(
                        FailedItem(record.id, "forced event vector failure") for record in records
                    )
                )
            return await original_upsert(collection, records)

        monkeypatch.setattr(BaseLLMClient, "chat_with_schema", extract_transient_entity)
        monkeypatch.setattr(store, "upsert", fail_event_upserts)
        with pytest.raises(ExtractionError) as raised:
            await engine.extract(initial, ExtractionOptions(contract="minimal"))
        assert raised.value.code == "extraction_rolled_back"
        assert "关系与向量变更已全部回滚" in str(raised.value)

        async with engine._session_factory() as session:
            active_event_ids = set(
                (
                    await session.execute(
                        select(SourceEvent.id).where(
                            SourceEvent.source_id == initial.source_id,
                            SourceEvent.not_deleted(),
                        )
                    )
                )
                .scalars()
                .all()
            )
            entity_count = int(
                (await session.execute(select(func.count()).select_from(Entity))).scalar_one()
            )
            article = await session.get(Article, initial.source_id)
        assert active_event_ids == set(old_event_ids)
        assert entity_count == old_entity_count
        assert article is not None
        assert article.parse_status == ArticleParseStatus.EXTRACTION_FAILED.value
        assert {
            record.id
            for record in await store.get_many(
                engine._repositories.events.INDEX_NAME, old_event_ids
            )
        } == set(old_event_ids)
        assert {
            record.id
            for record in await store.get_many(
                engine._repositories.event_entities.INDEX_NAME, old_association_ids
            )
        } == set(old_association_ids)


async def test_chunk_ref_json_round_trip_extracts_in_a_new_engine(stub_ai, tmp_path) -> None:
    config = _config(tmp_path)
    async with DataEngine(config) as first_engine:
        original = await first_engine.ingest(_sample_file(tmp_path))
        portable = original.model_dump_json()

    restored = ChunkSetRef.model_validate_json(portable)
    async with DataEngine(config) as second_engine:
        extracted = await second_engine.extract(restored, ExtractionOptions(contract="minimal"))
        assert extracted.source_id == restored.source_id
        assert extracted.chunk_ids == restored.chunk_ids
        assert extracted.event_ids


async def test_event_ref_json_round_trip_loads_portable_details_in_a_new_engine(
    stub_ai, tmp_path
) -> None:
    config = _config(tmp_path)
    async with DataEngine(config) as first_engine:
        chunk_ref = await first_engine.ingest(_sample_file(tmp_path))
        extracted = await first_engine.extract(chunk_ref, ExtractionOptions(contract="minimal"))
        portable = extracted.model_dump_json()

    restored = EventSetRef.model_validate_json(portable)
    async with DataEngine(config) as second_engine:
        details = await second_engine.load_events(restored)

        assert tuple(detail.id for detail in details) == restored.event_ids
        assert details[0].data_source_id == restored.data_source_id
        assert details[0].source_id == restored.source_id
        assert details[0].entities
        assert EventDetail.model_validate_json(details[0].model_dump_json()) == details[0]

        outside_scope = restored.model_copy(update={"source_id": "different-source"})
        with pytest.raises(StalePipelineReferenceError) as exc_info:
            await second_engine.load_events(outside_scope)
        assert exc_info.value.code == "stale_event_reference"


@pytest.mark.parametrize("source_kind", ["chat", "recording"])
async def test_chat_and_recording_reach_extract_contract(stub_ai, tmp_path, source_kind) -> None:
    async with DataEngine(_config(tmp_path / source_kind)) as engine:
        data_source_id = await engine._ensure_source()
        source_id = (
            "22222222-2222-2222-2222-222222222222"
            if source_kind == "chat"
            else "33333333-3333-3333-3333-333333333333"
        )
        descriptor = SourceDescriptor(
            data_source_id=data_source_id,
            source_type=source_kind,
            source_id=source_id,
            title=f"{source_kind} sample",
        )
        sample_content = "Acme Corp, an AI company, raised funding."
        if source_kind == "chat":
            source = ConversationSource(
                descriptor=descriptor,
                units=(
                    ParsedUnit(
                        unit_key="u1",
                        content=sample_content,
                        speaker="Alice",
                        timestamp=datetime(2024, 1, 1, tzinfo=UTC),
                    ),
                ),
            )
        else:
            source = RecordingSource(
                descriptor=descriptor,
                units=(
                    ParsedUnit(
                        unit_key="u1",
                        content=sample_content,
                        speaker="Speaker 1",
                        start_ms=0,
                        end_ms=2000,
                    ),
                ),
            )
        parsed = await engine.parse(source)
        chunks = await engine.chunk(parsed)
        chunk_ref = await engine.index(chunks, descriptor)
        state = await engine.source_state(source_id)
        chunk = await engine.read_chunk(source_id, chunk_ref.chunk_ids[0])
        assert state is not None and state.source_type == source_kind
        assert chunk is not None and chunk.source_type == chunk_ref.source_type == source_kind
        event_ref = await engine.extract(chunk_ref, ExtractionOptions(contract="minimal"))
        assert event_ref.source_type == source_kind
        assert event_ref.event_ids


async def test_drop_event_commits_survivors_and_links_with_real_schema_parser(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from sqlalchemy import select

    from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
    from aimlab.sag.core.ai.models import LLMResponse
    from aimlab.sag.db.models import SourceChunk, SourceEvent

    class Client(BaseLLMClient):
        def __init__(self):
            self.config = SimpleNamespace(structured_output_mode="json_schema")
            self.calls = 0

        async def chat(self, messages, **kwargs):
            self.calls += 1
            assert "validate_response_schema" not in kwargs
            event = {
                **_CANNED_EXTRACTION["data"]["items"][0],
                "reason": "Input describes a financing event",
                "references": [1],
            }
            # Test both kinds of bad node, a preserved subtree, and promotion.
            items = [
                {
                    **event,
                    "content": "",
                    "children": [
                        {
                            **event,
                            "title": "promoted",
                            "children": [
                                {**event, "title": "grandchild"},
                            ],
                        },
                    ],
                },
                {
                    **event,
                    "title": "unknown-only",
                    "entities": [
                        {"type": "not-in-whitelist", "name": "X", "description": "X"},
                    ],
                },
                {**event, "title": "sibling"},
            ]
            return LLMResponse(
                content=json.dumps({"type": "response", "data": {"items": items}}),
                model="test",
            )

        async def chat_stream(self, messages, **kwargs):
            yield "", None

    client = Client()
    wrapped = LLMRetryClient(client, max_retries=0)

    async def get_llm(self):
        return wrapped

    async def get_embedding(self):
        return _FakeEmbeddingClient()

    monkeypatch.setattr("aimlab.sag.core.adapters.defaults.OpenAILLMAdapter._get", get_llm)
    monkeypatch.setattr(
        "aimlab.sag.core.adapters.defaults.OpenAIEmbeddingAdapter._get", get_embedding
    )
    async with DataEngine(_config(tmp_path)) as engine:
        chunks = await engine.ingest(_sample_file(tmp_path), max_tokens=32)
        assert len(chunks.chunk_ids) >= 2
        ref = await engine.extract(chunks, ExtractionOptions(on_contract_violation="drop_event"))
        events = await engine.load_events(ref)
        count = len(chunks.chunk_ids)
        assert client.calls == count
        assert len(events) == count * 3
        assert {event.title for event in events} == {"promoted", "grandchild", "sibling"}
        async with engine._session_factory() as session:
            persisted = (
                (
                    await session.execute(
                        select(SourceEvent).where(SourceEvent.id.in_(ref.event_ids))
                    )
                )
                .scalars()
                .all()
            )
            stored_chunks = (
                (
                    await session.execute(
                        select(SourceChunk).where(SourceChunk.id.in_(chunks.chunk_ids))
                    )
                )
                .scalars()
                .all()
            )
        chunk_order = {chunk.id: chunk.rank for chunk in stored_chunks}
        ordered = sorted(persisted, key=lambda event: event.rank)
        assert [chunk_order[event.chunk_id] for event in ordered] == sorted(
            chunk_order[event.chunk_id] for event in ordered
        )
        for chunk_id in chunks.chunk_ids:
            group = {event.title: event for event in persisted if event.chunk_id == chunk_id}
            assert group["promoted"].parent_id is None
            assert group["grandchild"].parent_id == group["promoted"].id
            assert group["grandchild"].level == group["promoted"].level + 1
            assert group["sibling"].parent_id is None
            assert all(event.references for event in group.values())
        # Reloaded details include durable entity associations, not just raw extraction JSON.
        assert all(event.entities for event in events)
        assert ref.stats["events_seen"] == count * 5
        assert ref.stats["events_dropped"] == count * 2
        assert ref.stats["events_kept"] == count * 3
        assert ref.stats["events_promoted"] == count
        assert ref.stats["validation_retry_count"] == 0


def _chunk_resume_request(*, parent=False):
    text = "\n\n".join(
        f"Acme fact {i}: Acme builds memory software for agents and works with Pebblebed on research."
        for i in range(8)
    )
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id="chunk-resume",
            idempotency_key="chunk-resume",
            request_digest=hashlib.sha256(text.encode()).hexdigest(),
            fence_scope="resume-ds",
            fence_token=1,
            owner_id="worker",
            lease_seconds=30,
        ),
        source=ArticleSource(
            content=text,
            descriptor=SourceDescriptor(
                data_source_id="resume-ds",
                source_id="resume-source",
                source_type="article",
                title="Acme",
            ),
        ),
        chunk_options=ChunkOptions(max_tokens=32),
        extraction_options=ExtractionOptions(
            contract="minimal",
            enable_parent_summary=parent,
            execution={"max_concurrency": 3},
        ),
    )


@pytest.mark.parametrize("parent", [False, True])
async def test_chunk_checkpoint_reuses_success_and_empty_after_restart(
    stub_ai, monkeypatch, tmp_path, parent
):
    from sqlalchemy import select

    from aimlab.sag.db import SourceEvent
    from aimlab.sag.exceptions import LLMTimeoutError
    from aimlab.sag.modules.extract.extractor import ChunkExtractionSuccess
    from aimlab.sag.modules.extract.processor import ExtractionGenerationStats

    request = _chunk_resume_request(parent=parent)
    calls = {}
    failed_id = None
    empty_id = None
    success_id = None
    original_ids = None
    succeeded = set()
    successes_saved = asyncio.Event()
    observed = []
    async with DataEngine(_config(tmp_path), data_source_id="resume-ds") as engine:
        extractor = engine._extract_adapter.extractor
        original = extractor.extract_from_chunk

        async def extract(chunk, config):
            nonlocal failed_id, empty_id, success_id
            calls[chunk.id] = calls.get(chunk.id, 0) + 1

            def record_success(worker):
                if not worker.cancelled() and worker.exception() is None:
                    succeeded.add(chunk.id)
                    if len(succeeded) == 2:
                        successes_saved.set()

            if chunk.rank in (0, 2):
                # Fail only after both successful workers have finished their
                # mandatory checkpoints and completion accounting.
                asyncio.current_task().add_done_callback(record_success)
            if chunk.rank == 0:
                empty_id = chunk.id
                return ChunkExtractionSuccess(events=(), stats=ExtractionGenerationStats())
            if chunk.rank == 1:
                failed_id = chunk.id
                await successes_saved.wait()
                raise LLMTimeoutError("injected timeout")
            if chunk.rank == 2:
                success_id = chunk.id
                return await original(chunk, config)
            await asyncio.Event().wait()

        monkeypatch.setattr(extractor, "extract_from_chunk", extract)
        failed = await asyncio.wait_for(
            engine.process_source(request, observer=observed.append), timeout=10
        )
        assert failed.status == "failed" and failed.retryable
        assert failed.checkpoint == "indexed"
        progress = failed.extraction_progress
        assert progress["chunk_total"] > 3
        assert progress["failed_chunk_ids"] == [failed_id]
        assert set(progress["succeeded_chunk_ids"]) == {empty_id, success_id}
        assert progress["chunk_pending"] == progress["chunk_total"] - 3
        failure_event = next(
            event
            for event in observed
            if isinstance(event, StageEvent) and event.stage == "extract" and event.type == "failed"
        )
        assert failure_event.completed == 3
        assert failure_event.total == progress["chunk_total"]
        state = await engine._operations().execution(request.context.operation_id)
        original_ids = state.work_payload["chunk_ref"]["chunk_ids"]
        records = state.work_payload["extraction_progress"]["chunks"]
        assert records[empty_id]["events"] == []
        assert records[failed_id]["failure"]["code"] == "llm_timeout"
        async with engine._session_factory() as session:
            assert not (await session.scalars(select(SourceEvent))).all()

    before = dict(calls)
    async with DataEngine(_config(tmp_path), data_source_id="resume-ds") as engine:
        extractor = engine._extract_adapter.extractor
        original = extractor.extract_from_chunk

        async def count(chunk, config):
            calls[chunk.id] = calls.get(chunk.id, 0) + 1
            return await original(chunk, config)

        monkeypatch.setattr(extractor, "extract_from_chunk", count)
        completed = await engine.process_source(request)
        assert completed.status == "succeeded", completed
        assert completed.result["chunk_ref"]["chunk_ids"] == original_ids
        assert calls[failed_id] == 2
        assert all(
            count == before.get(key, 0) + (key not in succeeded) for key, count in calls.items()
        )
        assert completed.extraction_progress["chunk_failed"] == 0
        assert completed.extraction_progress["chunk_succeeded"] == len(original_ids)
        assert completed.result["event_ref"]["stats"]["chunk_reused"] == len(succeeded)
        event_ids = completed.result["event_ref"]["event_ids"]
        async with engine._session_factory() as session:
            events = (
                await session.scalars(select(SourceEvent).where(SourceEvent.id.in_(event_ids)))
            ).all()
            assert len(events) == len(set(event_ids))
            assert all(event.extra_data["raw_entities"]["entities"] for event in events)
            if parent:
                assert completed.result["event_ref"]["parent_event_ids"]
        replay = await engine.process_source(request)
        assert replay.result == completed.result
        assert calls[failed_id] == 2


async def test_chunk_checkpoint_pause_flushes_and_resumes_immediately(
    stub_ai, monkeypatch, tmp_path
):
    from aimlab.sag.pipeline import CancellationToken

    request = _chunk_resume_request()
    token = CancellationToken()
    calls = {}
    async with DataEngine(_config(tmp_path), data_source_id="resume-ds") as engine:
        store = engine._operations()
        original_save = store.save_chunk_checkpoint
        original_extract = engine._extract_adapter.extractor.extract_from_chunk

        async def count(chunk, config):
            calls[chunk.id] = calls.get(chunk.id, 0) + 1
            return await original_extract(chunk, config)

        monkeypatch.setattr(engine._extract_adapter.extractor, "extract_from_chunk", count)

        async def save(*args, **kwargs):
            result = await original_save(*args, **kwargs)
            if kwargs.get("chunk_id") is not None:
                token.cancel()
            return result

        monkeypatch.setattr(store, "save_chunk_checkpoint", save)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request, cancellation=token)
        paused = await engine.get_operation_status(request.context.operation_id)
        assert paused.status == "failed" and paused.retryable
        assert paused.failure_code == "cancelled"
        saved = paused.extraction_progress["succeeded_chunk_ids"]
        assert saved
        assert paused.extraction_progress["pending_chunk_ids"]
        before = dict(calls)
        monkeypatch.setattr(store, "save_chunk_checkpoint", original_save)
        completed = await engine.process_source(request, cancellation=CancellationToken())
        assert completed.status == "succeeded"
        assert all(calls[key] == before[key] for key in saved)


@pytest.mark.parametrize("change", ["model", "chunk", "entities"])
async def test_chunk_checkpoint_rejects_changed_inputs(stub_ai, monkeypatch, tmp_path, change):
    from aimlab.sag.pipeline import CancellationToken

    request = _chunk_resume_request()
    token = CancellationToken()
    async with DataEngine(_config(tmp_path), data_source_id="resume-ds") as engine:
        store = engine._operations()
        original = store.save_chunk_checkpoint

        async def save(*args, **kwargs):
            result = await original(*args, **kwargs)
            if kwargs.get("chunk_id") is not None:
                token.cancel()
            return result

        monkeypatch.setattr(store, "save_chunk_checkpoint", save)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request, cancellation=token)
    config = _config(tmp_path)
    if change == "model":
        config.llm.model = "changed-model"
    async with DataEngine(config, data_source_id="resume-ds") as engine:
        if change != "model":
            from sqlalchemy import update

            from aimlab.sag.db import EntityType, SourceChunk

            async with engine._session_factory() as session:
                if change == "chunk":
                    await session.execute(update(SourceChunk).values(content="changed input"))
                else:
                    await session.execute(update(EntityType).values(description="changed contract"))
                await session.commit()

        async def must_not_generate(*args, **kwargs):
            pytest.fail("changed model must not reuse or generate into an old checkpoint")

        monkeypatch.setattr(
            engine._extract_adapter.extractor, "extract_from_chunk", must_not_generate
        )
        failed = await engine.process_source(request)
        assert failed.status == "failed"
        assert failed.failure_code == "conflict"
        assert failed.retryable is False


async def test_chunk_checkpoint_write_failure_never_commits(stub_ai, monkeypatch, tmp_path):
    from sqlalchemy import select

    from aimlab.sag.db import SourceEvent

    request = _chunk_resume_request()
    async with DataEngine(_config(tmp_path), data_source_id="resume-ds") as engine:
        store = engine._operations()
        original = store.save_chunk_checkpoint
        writes = 0

        async def save(*args, **kwargs):
            nonlocal writes
            if kwargs.get("chunk_id") is not None:
                writes += 1
                if writes == 2:
                    raise RuntimeError("checkpoint storage unavailable")
            return await original(*args, **kwargs)

        monkeypatch.setattr(store, "save_chunk_checkpoint", save)
        failed = await engine.process_source(request)
        assert failed.status == "failed"
        assert failed.checkpoint == "indexed"
        assert failed.retryable
        execution = await store.execution(request.context.operation_id)
        saved = set(execution.work_payload["extraction_progress"]["chunks"])
        assert saved
        before = writes
        await asyncio.sleep(0)
        assert writes == before  # no orphan workers keep mutating after failure
        async with engine._session_factory() as session:
            assert not (await session.scalars(select(SourceEvent))).all()
        monkeypatch.setattr(store, "save_chunk_checkpoint", original)
        calls = []
        original_extract = engine._extract_adapter.extractor.extract_from_chunk

        async def count(chunk, config):
            calls.append(chunk.id)
            return await original_extract(chunk, config)

        monkeypatch.setattr(engine._extract_adapter.extractor, "extract_from_chunk", count)
        completed = await engine.process_source(request)
        assert completed.status == "succeeded"
        assert not saved.intersection(calls)


async def test_chunk_checkpoint_accumulates_reported_usage_without_recounting_cache(
    monkeypatch, tmp_path
):
    from aimlab.sag.core.ai.base import LLMRetryClient
    from aimlab.sag.core.ai.models import LLMResponse, LLMUsage
    from aimlab.sag.exceptions import LLMTimeoutError

    async def embedding(self):
        return _FakeEmbeddingClient()

    monkeypatch.setattr("aimlab.sag.core.adapters.defaults.OpenAIEmbeddingAdapter._get", embedding)
    calls = 0
    timeout_once = True

    async def chat(self, messages, **kwargs):
        nonlocal calls, timeout_once
        if timeout_once:
            timeout_once = False
            raise LLMTimeoutError("unknown upstream consumption")
        calls += 1
        payload = (
            _CANNED_PARENT_EXTRACTION
            if "validated child events" in messages[0].content
            else _CANNED_EXTRACTION
        )
        return LLMResponse(
            content=json.dumps(payload),
            model="stub",
            usage=LLMUsage(
                prompt_tokens=3,
                completion_tokens=4,
                total_tokens=7,
            ),
        )

    monkeypatch.setattr(LLMRetryClient, "chat", chat)
    request = _chunk_resume_request(parent=True)
    async with DataEngine(_config(tmp_path), data_source_id="resume-ds") as engine:
        failed = await engine.process_source(request)
        assert failed.status == "failed" and failed.retryable
        usage = failed.extraction_progress["token_usage"]
        assert usage["total_tokens"] == calls * 7
        assert usage["unknown_calls"] == 1
        assert usage["complete"] is False
        remaining_chunks = (
            failed.extraction_progress["chunk_failed"] + failed.extraction_progress["chunk_pending"]
        )
        before = calls
        completed = await engine.process_source(request)
        assert completed.status == "succeeded"
        usage = completed.extraction_progress["token_usage"]
        assert calls == before + remaining_chunks + 1  # unfinished Chunks plus the parent summary
        assert usage["total_tokens"] == calls * 7
        assert usage["reported_calls"] == calls
        assert usage["complete"] is False
        assert (
            await engine.process_source(request)
        ).extraction_progress == completed.extraction_progress
        assert usage["total_tokens"] == calls * 7


async def test_chunk_checkpoint_terminal_failure_keeps_summary_but_does_not_retry(
    stub_ai, monkeypatch, tmp_path
):
    from aimlab.sag.exceptions import LLMConfigurationError

    request = _chunk_resume_request()
    calls = 0
    async with DataEngine(_config(tmp_path), data_source_id="resume-ds") as engine:

        async def reject(chunk, config):
            nonlocal calls
            calls += 1
            raise LLMConfigurationError("bad model")

        monkeypatch.setattr(engine._extract_adapter.extractor, "extract_from_chunk", reject)
        failed = await engine.process_source(request)
        assert failed.status == "failed" and failed.retryable is False
        assert failed.extraction_progress["chunk_failed"] == calls
        assert failed.extraction_progress["retryable_chunk_ids"] == []
        assert failed.result is None
        execution = await engine._operations().execution(request.context.operation_id)
        assert not execution.work_payload  # terminal generation cleanup remains unchanged
        before = calls
        replay = await engine.process_source(request)
        assert replay.extraction_progress == failed.extraction_progress
        assert calls == before
