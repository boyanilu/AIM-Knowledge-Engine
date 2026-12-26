from __future__ import annotations

import asyncio

import pytest

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig, RelationalConfig
from aimlab.sag.pipeline import (
    CancellationToken,
    ChunkSetRef,
    ChunkStep,
    EventSetRef,
    ExtractStep,
    FailurePolicy,
    IndexError,
    IndexOptions,
    IndexStep,
    ItemFailure,
    ParseStep,
    PipelineCancelledError,
    PipelineComponents,
    PipelineContext,
    PipelinePlan,
    PipelineRunner,
    SearchHit,
    SearchOptions,
    SearchRequest,
    SearchResult,
    SearchScope,
    SearchStep,
    SourceDescriptor,
    StageEvent,
    StageInputError,
    TextSource,
)


class FakeIndex:
    async def index(self, chunks, descriptor, options):
        del options
        return ChunkSetRef(
            data_source_id=descriptor.data_source_id,
            source_type=descriptor.source_type,
            source_id=descriptor.source_id or "source",
            source_version=chunks.source_version,
            chunk_version=chunks.chunk_version,
            chunk_ids=tuple(f"id-{item.client_key}" for item in chunks.chunks),
            client_key_to_chunk_id={
                item.client_key: f"id-{item.client_key}" for item in chunks.chunks
            },
            relation_status="succeeded",
            vector_status="succeeded",
        )


class PartialIndex(FakeIndex):
    async def index(self, chunks, descriptor, options):
        ref = await super().index(chunks, descriptor, options)
        partial = ref.model_copy(
            update={
                "vector_status": "partial",
                "failed_items": (
                    ItemFailure(
                        item_id=ref.chunk_ids[0],
                        code="vector_failed",
                        message="temporary",
                        retryable=True,
                    ),
                ),
            }
        )
        raise IndexError(
            "partial",
            stage="index",
            partial_result=partial,
            retryable=True,
        )


class FailingIndex:
    async def index(self, chunks, descriptor, options):
        del chunks, descriptor, options
        raise RuntimeError("relation failed")


class FakeExtract:
    def __init__(self) -> None:
        self.targets = []

    async def extract(self, target, options, *, cancellation=None):
        del options
        self.targets.append(target)
        return EventSetRef(
            data_source_id=target.data_source_id,
            source_type=target.source_type,
            source_id=target.source_id,
            source_version=target.source_version,
            chunk_version=target.chunk_version,
            extract_version="ev",
            chunk_ids=target.chunk_ids,
            event_ids=("event",),
            relation_status="succeeded",
            vector_status="succeeded",
        )


class FakeSearch:
    def __init__(self) -> None:
        self.calls = 0

    async def search(self, request):
        self.calls += 1
        await asyncio.sleep(0)
        return SearchResult(
            query=request.query,
            original_query=request.query,
            chunks=(
                SearchHit(
                    id=request.query,
                    source_id=request.scope.source_ids[0] if request.scope.source_ids else "source",
                    data_source_id=request.scope.data_source_ids[0],
                    content=request.query,
                    score=1.0,
                ),
            ),
        )


def plan() -> PipelinePlan:
    descriptor = SourceDescriptor(data_source_id="ds", source_type="text", source_id="source")
    request = SearchRequest(
        query="q",
        scope=SearchScope(data_source_ids=("ds",), source_ids=("source",)),
        options=SearchOptions(strategy="vector", return_type="chunk"),
    )
    return PipelinePlan(
        parse=ParseStep(source=TextSource(text="# T\nbody", descriptor=descriptor)),
        chunk=ChunkStep(),
        index=IndexStep(descriptor=descriptor, options=IndexOptions()),
        extract=ExtractStep(),
        search=SearchStep(request=request),
    )


async def test_runner_complete_chain_uses_only_local_outputs() -> None:
    extract = FakeExtract()
    search = FakeSearch()
    events: list[StageEvent] = []
    context = PipelineContext(
        observer=events.append,
        index_adapter=FakeIndex(),
        extract_adapter=extract,
        search_adapter=search,
    )
    result = await PipelineRunner().run(plan(), context=context)
    assert result.parsed and result.chunks and result.chunk_ref and result.event_ref
    assert result.search_result and result.search_result.query == "q"
    assert extract.targets == [result.chunk_ref]
    assert not result.errors
    assert [(event.stage, event.type) for event in events] == [
        ("parse", "started"),
        ("parse", "succeeded"),
        ("chunk", "started"),
        ("chunk", "succeeded"),
        ("index", "started"),
        ("index", "succeeded"),
        ("extract", "started"),
        ("extract", "succeeded"),
        ("search", "started"),
        ("search", "succeeded"),
    ]


async def test_continue_items_uses_explicit_partial_result() -> None:
    extract = FakeExtract()
    context = PipelineContext(
        index_adapter=PartialIndex(), extract_adapter=extract, search_adapter=FakeSearch()
    )
    result = await PipelineRunner().run(
        plan().model_copy(update={"failure_policy": FailurePolicy.CONTINUE_ITEMS}),
        context=context,
    )
    assert result.chunk_ref and result.chunk_ref.vector_status == "partial"
    assert result.event_ref and extract.targets == [result.chunk_ref]
    assert result.errors[0]["stage"] == "index"


async def test_fail_fast_raises_and_does_not_run_dependent_steps() -> None:
    search = FakeSearch()
    events: list[StageEvent] = []
    context = PipelineContext(
        observer=events.append,
        index_adapter=FailingIndex(),
        extract_adapter=FakeExtract(),
        search_adapter=search,
    )
    with pytest.raises(IndexError, match=r"索引失败 \(RuntimeError\)"):
        await PipelineRunner().run(plan(), context=context)
    assert search.calls == 0
    assert ("index", "failed") in [(event.stage, event.type) for event in events]
    assert not any(event.stage in {"extract", "search"} for event in events)


async def test_continue_items_runs_explicit_search_after_index_failure() -> None:
    search = FakeSearch()
    context = PipelineContext(
        index_adapter=FailingIndex(),
        extract_adapter=FakeExtract(),
        search_adapter=search,
    )
    result = await PipelineRunner().run(
        plan().model_copy(update={"failure_policy": FailurePolicy.CONTINUE_ITEMS}),
        context=context,
    )
    assert result.search_result and search.calls == 1
    assert result.event_ref is None


async def test_runner_validates_missing_upstream_before_execution() -> None:
    with pytest.raises(StageInputError, match="ParsedSource"):
        await PipelineRunner().run(
            PipelinePlan(chunk=ChunkStep()),
            context=PipelineContext(),
        )


async def test_observer_failure_is_best_effort() -> None:
    def broken_observer(event: StageEvent) -> None:
        del event
        raise RuntimeError("observer down")

    result = await PipelineRunner().run(
        PipelinePlan(parse=ParseStep(source=TextSource(text="body"))),
        context=PipelineContext(observer=broken_observer),
    )
    assert result.parsed


async def test_concurrent_searches_keep_request_results_isolated() -> None:
    search = FakeSearch()
    runner = PipelineRunner()

    async def one(index: int) -> str:
        request = SearchRequest(
            query=f"q-{index}",
            scope=SearchScope(data_source_ids=("ds",)),
            options=SearchOptions(strategy="vector", return_type="chunk"),
        )
        result = await runner.run(
            PipelinePlan(search=SearchStep(request=request)),
            context=PipelineContext(search_adapter=search),
        )
        assert result.search_result
        return result.search_result.chunks[0].id

    values = await asyncio.gather(*(one(index) for index in range(100)))
    assert values == [f"q-{index}" for index in range(100)]


async def test_external_component_mode_validates_contract_without_builtin_schema() -> None:
    lifecycle: list[str] = []

    async def validate() -> None:
        lifecycle.append("validated")

    async def close() -> None:
        lifecycle.append("closed")

    config = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(provider="mysql", user="u", password="p", database="d"),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    components = PipelineComponents(
        index_adapter=FakeIndex(),
        extract_adapter=FakeExtract(),
        search_adapter=FakeSearch(),
        validate_contract=validate,
        aclose=close,
    )
    engine = DataEngine.from_components(config=config, components=components)
    async with engine:
        parsed = await engine.parse(
            TextSource(
                text="body",
                descriptor=SourceDescriptor(data_source_id="ds", source_type="text"),
            )
        )
        chunks = await engine.chunk(parsed)
        ref = await engine.index(chunks, parsed.descriptor)
        assert ref.data_source_id == "ds"
        search_result = await engine.search(plan().search.request)  # type: ignore[union-attr]
        assert search_result.chunks[0].data_source_id == "ds"
    assert lifecycle == ["validated", "closed"]


async def test_cancellation_emits_cancelled_without_closing_shared_components() -> None:
    token = CancellationToken()
    token.cancel()
    events: list[StageEvent] = []
    with pytest.raises(PipelineCancelledError, match="流水线已取消"):
        await PipelineRunner().run(
            PipelinePlan(parse=ParseStep(source=TextSource(text="body"))),
            context=PipelineContext(observer=events.append, cancellation=token),
        )
    assert [(event.stage, event.type) for event in events] == [("parse", "cancelled")]
