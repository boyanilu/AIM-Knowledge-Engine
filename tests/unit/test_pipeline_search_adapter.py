from __future__ import annotations

import re
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from aimlab.sag._pipeline_adapters import BuiltinSearchAdapter
from aimlab.sag.core.adapters import Capability, Filter
from aimlab.sag.core.adapters.defaults import (
    ESVectorStore,
    LanceDBVectorStore,
    PgVectorStoreAdapter,
)
from aimlab.sag.core.storage.repositories.event_entity_repository import EventEntityRepository
from aimlab.sag.core.storage.repositories.event_repository import EventVectorRepository
from aimlab.sag.core.storage.repositories.search_scope import (
    RepositorySearchScope,
    get_search_scope,
    reset_search_scope,
    set_search_scope,
)
from aimlab.sag.core.storage.repositories.source_chunk_repository import SourceChunkRepository
from aimlab.sag.modules.search.atomic import AtomicSearchExecutor
from aimlab.sag.modules.search.catalog import builtin_executor_specs
from aimlab.sag.modules.search.orchestrator import SearchOrchestrator
from aimlab.sag.modules.search.planning import SearchPlanResolver
from aimlab.sag.modules.search.registry import SearchExecutorRegistry, SearchProfileRegistry
from aimlab.sag.pipeline import (
    EntityRecallOptions,
    EventRecallOptions,
    QueryProcessingOptions,
    RankingOptions,
    RecallOptions,
    SearchOptions,
    SearchOutputOptions,
    SearchPlanError,
    SearchRequest,
    SearchScope,
    StageInputError,
    UnknownSearchStrategyError,
)


class QueryCapturingStore:
    provider = "es"

    def __init__(self) -> None:
        self.requests = []

    async def query(self, collection, request):
        self.requests.append((collection, request))
        return []


class ScopeResult:
    def __init__(self, chunk_ids: list[str]) -> None:
        self.chunk_ids = chunk_ids

    def scalars(self):
        return self

    def all(self):
        return self.chunk_ids


class ScopeSessionFactory:
    def __init__(self, chunk_ids: list[str]) -> None:
        self.chunk_ids = chunk_ids
        self.statements = []

    def __call__(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        del exc

    async def execute(self, statement):
        self.statements.append(statement)
        return ScopeResult(self.chunk_ids)


def _filter_fields(expression: Filter | None) -> set[str]:
    if expression is None:
        return set()
    fields = {expression.field} if expression.field else set()
    for child in expression.children:
        fields.update(_filter_fields(child))
    return fields


CHUNK_ROWS = {
    "c1": {
        "chunk_id": "c1",
        "source_id": "s1",
        "data_source_id": "ds",
        "heading": "allowed",
        "content": "visible content",
    },
    "c2": {
        "chunk_id": "c2",
        "source_id": "s2",
        "data_source_id": "ds",
        "heading": "other source",
        "content": "other visible content",
    },
    "c3": {
        "chunk_id": "c3",
        "source_id": "s1",
        "data_source_id": "ds",
        "heading": "blocked",
        "content": "secret content",
    },
}

ATOMIC_EVENTS = {
    "e1": {**CHUNK_ROWS["c1"], "event_id": "e1", "title": "allowed", "chunk_id": "c1"},
    "e2": {**CHUNK_ROWS["c2"], "event_id": "e2", "title": "other source", "chunk_id": "c2"},
    "e3": {**CHUNK_ROWS["c3"], "event_id": "e3", "title": "blocked", "chunk_id": "c3"},
}
ATOMIC_SCORES = {"e1": 0.9, "e2": 0.8, "e3": 0.7}


class AtomicEvents:
    """事项仓储替身：按 search_scope.source_ids 过滤，模拟后端范围下推。"""

    def __init__(self, scopes: list[Any] | None = None) -> None:
        self.scopes = scopes if scopes is not None else []

    def _visible(self) -> list[dict[str, Any]]:
        scope = get_search_scope()
        rows = list(ATOMIC_EVENTS.values())
        if scope and scope.source_ids:
            rows = [row for row in rows if row["source_id"] in scope.source_ids]
        return rows

    async def search_similar_by_title(
        self,
        query_vector: list[float],
        *,
        k: int = 10,
        event_ids: list[str] | None = None,
        exclude_event_ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del query_vector, kwargs
        self.scopes.append(get_search_scope())
        excluded = set(exclude_event_ids or ())
        wanted = set(event_ids) if event_ids else None
        rows = [
            {**row, "score": ATOMIC_SCORES[row["event_id"]]}
            for row in self._visible()
            if row["event_id"] not in excluded and (wanted is None or row["event_id"] in wanted)
        ]
        rows.sort(key=lambda row: -row["score"])
        return rows[:k]

    async def search_bm25_by_text(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        del args, kwargs
        return []

    async def get_events_by_ids(self, event_ids: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        return [ATOMIC_EVENTS[event_id] for event_id in event_ids if event_id in ATOMIC_EVENTS]

    async def get_events_by_chunk_ids(
        self, chunk_ids: list[str], **kwargs: Any
    ) -> list[dict[str, Any]]:
        del kwargs
        wanted = set(chunk_ids)
        return [row for row in ATOMIC_EVENTS.values() if row["chunk_id"] in wanted]


class AtomicEntities:
    async def search_similar_batch(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        del args, kwargs
        return []

    async def search_by_query_bm25(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        del args, kwargs
        return []

    async def get_entities_by_ids(self, entity_ids: list[str], **kwargs: Any) -> list[dict]:
        del kwargs
        return [{"entity_id": entity_id, "name": entity_id} for entity_id in entity_ids]


class AtomicRelations:
    async def get_relations_by_entity_ids_limited(self, *a: Any, **k: Any) -> list[dict[str, Any]]:
        del a, k
        return []

    async def score_relations_by_event_ids(self, *a: Any, **k: Any) -> list[dict[str, Any]]:
        del a, k
        return []


class AtomicRelationalRelations:
    async def fetch_relations_by_event_ids(self, *a: Any, **k: Any) -> list[dict[str, Any]]:
        del a, k
        return []

    async def fetch_event_ids_for_entities(self, *a: Any, **k: Any) -> list[str]:
        del a, k
        return []


class AtomicChunks:
    storage_mode = "normal"

    async def search_similar_by_content(self, *a: Any, **k: Any) -> list[dict[str, Any]]:
        del a, k
        return []

    async def get_chunks_by_ids(self, chunk_ids: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        return [CHUNK_ROWS[chunk_id] for chunk_id in chunk_ids if chunk_id in CHUNK_ROWS]


class AtomicEmbedding:
    async def generate(self, text: str) -> list[float]:
        del text
        return [1.0, 0.0]

    async def batch_generate(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class AtomicLLM:
    """NER 返回空实体（atomic 的 entity_lexical_fallback=False 会直接放弃实体通道）；
    精选按候选原序全量回传方括号索引，让断言只反映召回与排序，不掺入模型偏好。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def chat_with_schema(self, messages, response_schema=None, **kwargs: Any):
        self.calls.append({"messages": messages, "schema": response_schema, **kwargs})
        required = (response_schema or {}).get("required") or ()
        if "named_entities" in required:
            return {"named_entities": []}
        rendered = "\n".join(str(message.content) for message in messages)
        indexes = sorted({int(item) for item in re.findall(r"\[(\d+)\]", rendered)})
        return {"useful_relations": [f"[{index}]" for index in indexes]}


class AtomicPrompts:
    def get_template_config(self, name: str) -> dict[str, Any]:
        del name
        return {"version": "test", "template": "{query}", "variables": ["query"]}

    def render(self, name: str, **kwargs: Any) -> str:
        del name
        return str(kwargs)


class CapturingSearcher:
    """atomic 执行器的依赖壳：记录进入仓储层的 search_scope。"""

    def __init__(self) -> None:
        self.scopes: list[Any] = []
        self.llm = AtomicLLM()
        self.repositories = SimpleNamespace(
            entities=AtomicEntities(),
            events=AtomicEvents(self.scopes),
            event_entities=AtomicRelations(),
            event_entity_relations=AtomicRelationalRelations(),
            source_chunks=AtomicChunks(),
        )


def _adapter(
    *,
    searcher,
    session_factory=None,
    scope_resolver=None,
    available_capabilities=None,
    embedding=None,
    llm=None,
    rerank=None,
    prompts=None,
) -> BuiltinSearchAdapter:
    if session_factory is None:
        session_factory = object()
    profiles = SearchProfileRegistry.with_builtins()
    executors = SearchExecutorRegistry(
        builtin_executor_specs(
            session_factory=session_factory,
            repositories=getattr(searcher, "repositories", None),
            vector_searcher=getattr(searcher, "_vector_searcher", None),
            embedding=embedding or (AtomicEmbedding() if hasattr(searcher, "llm") else None),
            llm=llm or getattr(searcher, "llm", None),
            rerank=rerank,
            prompts=prompts or (AtomicPrompts() if hasattr(searcher, "llm") else None),
        )
    )
    return BuiltinSearchAdapter(
        orchestrator=SearchOrchestrator(
            profiles=profiles,
            executors=executors,
            available_capabilities=available_capabilities,
            scope_resolver=scope_resolver,
        )
    )


async def test_vector_profile_uses_its_dedicated_executor() -> None:
    class VectorCore:
        def __init__(self) -> None:
            self.configs = []

        async def search_chunks(self, *, query, data_source_ids, config):
            self.configs.append((query, data_source_ids, config))
            return {
                "sections": [
                    {
                        "chunk_id": "direct-vector",
                        "source_id": "s1",
                        "data_source_id": "ds",
                        "content": "vector result",
                        "score": 0.9,
                    }
                ],
                "_timings": {"vector": 0.01},
            }

    class SearcherShell:
        def __init__(self) -> None:
            self._vector_searcher = VectorCore()

    searcher = SearcherShell()
    adapter = _adapter(searcher=searcher)
    result = await adapter.search(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",)),
            options=SearchOptions(strategy="vector", return_type="chunk"),
        )
    )

    assert [hit.id for hit in result.chunks] == ["direct-vector"]
    assert searcher._vector_searcher.configs[0][2].top_k == 10
    assert result.stats["strategy"]["executor"] == "vector"
    # canonical stats 骨架：与 production 同构
    assert set(result.stats) >= {
        "recall",
        "ranking",
        "graph",
        "result",
        "timing",
        "prompts",
        "strategy",
    }
    assert result.stats["recall"] == {"chunk_vector": {"candidate_count": 1}}
    assert result.stats["ranking"] == {"method": "vector", "fallback_reason": None}
    assert result.stats["graph"] == {"enabled": False, "node_count": 0, "clue_count": 0}
    assert result.stats["result"] == {"event_count": 0, "chunk_count": 1}
    assert set(result.stats["timing"]) == {
        "query",
        "recall",
        "graph",
        "ranking",
        "hydrate",
        "total",
    }
    hit = result.chunks[0]
    assert hit.metadata == {"recall_channel": "chunk_vector"}
    assert result.graph is None


async def test_explicit_capability_fallback_reaches_vector_executor() -> None:
    class VectorCore:
        async def search_chunks(self, *, query, data_source_ids, config):
            del query, data_source_ids, config
            return {"sections": [{"chunk_id": "fallback", "content": "ok"}]}

    class SearcherShell:
        _vector_searcher = VectorCore()

    adapter = _adapter(
        searcher=SearcherShell(),
        available_capabilities=frozenset({Capability.VECTOR_KNN, Capability.FILTERED_KNN}),
    )
    result = await adapter.search(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",)),
            options=SearchOptions(
                strategy="pruned_expand_llm",
                fallback_strategy="vector",
                return_type="chunk",
            ),
        )
    )
    assert [hit.id for hit in result.chunks] == ["fallback"]
    assert result.stats["strategy"]["requested"] == "pruned_expand_llm"
    assert result.stats["strategy"]["resolved"] == "vector"
    assert result.stats["strategy"]["fallback_reason"]


async def test_missing_executor_uses_explicit_vector_fallback() -> None:
    class VectorCore:
        async def search_chunks(self, *, query, data_source_ids, config):
            del query, data_source_ids, config
            return {"sections": [{"chunk_id": "executor-fallback", "content": "ok"}]}

    class SearcherShell:
        _vector_searcher = VectorCore()

    adapter = _adapter(
        searcher=SearcherShell(),
        available_capabilities=frozenset(Capability),
    )
    result = await adapter.search(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",)),
            options=SearchOptions(
                strategy="pruned_expand_llm",
                fallback_strategy="vector",
                return_type="chunk",
            ),
        )
    )

    assert [hit.id for hit in result.chunks] == ["executor-fallback"]
    assert result.stats["strategy"]["requested"] == "pruned_expand_llm"
    assert result.stats["strategy"]["resolved"] == "vector"
    assert result.stats["strategy"]["fallback_reason"] == "search_executor_not_registered"


async def test_atomic_strategy_reaches_its_dedicated_executor() -> None:
    searcher = CapturingSearcher()
    adapter = _adapter(searcher=searcher)
    request = SearchRequest(
        query="q",
        scope=SearchScope(data_source_ids=("ds",)),
        options=SearchOptions(strategy="atomic", return_type="chunk"),
    )
    result = await adapter.search(request)
    assert result.chunks and searcher.scopes
    assert searcher.scopes[0].data_source_ids == ("ds",)
    assert result.stats["strategy"]["executor"] == "atomic"


def test_full_expand_profile_preserves_existing_production_defaults() -> None:
    # full_expand 必须走 ProductionSearchExecutor，同时保留 0.10 的默认精选契约。
    adapter = _adapter(searcher=CapturingSearcher())
    plan = adapter.orchestrator.resolver.resolve(SearchOptions(strategy="full_expand"))
    assert plan.executor == "production"
    assert plan.ranking.method == "llm"
    assert plan.ranking.llm_prompt_name == "select_useful_relations_local"
    assert plan.ranking.llm_include_thought_process is False
    assert plan.ranking.llm_select_top_n == 5
    assert plan.ranking.rerank_top_n == 100
    assert plan.recall.candidate_pool_size == 0


async def test_production_ranked_candidates_survive_final_chunk_cutoff(monkeypatch) -> None:
    searcher = CapturingSearcher()
    monkeypatch.setattr(
        searcher.repositories.events,
        "search_similar_by_content",
        searcher.repositories.events.search_similar_by_title,
        raising=False,
    )
    adapter = _adapter(searcher=searcher)
    options = {
        "strategy": "full_expand",
        "return_type": "chunk",
        "top_k": 1,
        "recall": {"entity": {"enabled": False}},
        "graph": {"enabled": False},
        "ranking": {"method": "vector"},
    }

    async def search(enabled):
        return await adapter.search(
            SearchRequest(
                query="q",
                scope=SearchScope(data_source_ids=("ds",)),
                options=SearchOptions(**options, output={"include_ranked_candidates": enabled}),
            )
        )

    off, on = await search(False), await search(True)
    assert off.chunks == on.chunks
    assert len(on.chunks) == 1
    assert len(on.stats["ranked_candidates"]) > 1
    assert on.stats["ranked_candidates"][0]["chunk_id"] == on.chunks[0].id


def test_atomic_profile_keeps_its_ablation_gates_open() -> None:
    """atomic profile 的"闸门全开"取值必须显式落在 plan 上，不能被 production 默认带走。"""

    adapter = _adapter(searcher=CapturingSearcher())
    plan = adapter.orchestrator.resolver.resolve(SearchOptions(strategy="atomic"))
    assert plan.executor == "atomic"
    assert plan.recall.candidate_pool_size == 0
    assert plan.recall.entity.max_events_per_entity == 1000
    assert plan.graph.event_threshold == 0.0
    assert plan.graph.seed_event_limit is None
    assert plan.ranking.method == "llm"
    assert plan.ranking.candidate_limit == 1000
    assert plan.ranking.rerank_top_n == 1000
    assert plan.ranking.llm_select_top_n == 5
    assert plan.ranking.llm_include_content is False
    assert plan.ranking.on_timeout == "error"


def test_atomic_executor_accepts_request_level_threshold_overrides() -> None:
    adapter = _adapter(searcher=CapturingSearcher())
    plan = adapter.orchestrator.resolver.resolve(
        SearchOptions(
            strategy="atomic",
            recall=RecallOptions(
                entity=EntityRecallOptions(vector_threshold=0.0),
                event=EventRecallOptions(vector_threshold=0.0),
            ),
        )
    )
    spec = adapter.orchestrator.executors.get(plan.executor)
    assert isinstance(spec.executor, AtomicSearchExecutor)
    assert plan.recall.entity.vector_threshold == 0.0
    assert plan.recall.event.vector_threshold == 0.0


async def test_atomic_executor_rejects_unsupported_query_rewrite() -> None:
    searcher = CapturingSearcher()
    adapter = _adapter(searcher=searcher)

    with pytest.raises(SearchPlanError, match="query.rewrite"):
        await adapter.search(
            SearchRequest(
                query="q",
                scope=SearchScope(data_source_ids=("ds",)),
                options=SearchOptions(
                    strategy="atomic",
                    query=QueryProcessingOptions(rewrite=True),
                ),
            )
        )
    assert not searcher.scopes


@pytest.mark.parametrize("strategy", ["pruned_expand_llm", "pruned_expand_rff"])
async def test_production_profiles_reject_when_executor_unregistered(strategy: str) -> None:
    class NoRepositories:
        _vector_searcher = object()

    adapter = _adapter(searcher=NoRepositories())
    with pytest.raises(SearchPlanError) as raised:
        await adapter.search(
            SearchRequest(
                query="q",
                scope=SearchScope(data_source_ids=("ds",)),
                options=SearchOptions(strategy=strategy),
            )
        )
    assert raised.value.code == "search_executor_not_registered"


async def test_source_scope_is_applied_to_atomic_executor() -> None:
    searcher = CapturingSearcher()
    adapter = _adapter(searcher=searcher)
    result = await adapter.search(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",), source_ids=("s1",)),
            options=SearchOptions(
                strategy="atomic",
                return_type="chunk",
            ),
        )
    )
    assert [hit.id for hit in result.chunks] == ["c1", "c3"]
    assert result.stats["strategy"]["resolved"] == "atomic"


async def test_atomic_now_produces_graph_output() -> None:
    """迁移后 atomic 与 production 共享 GraphCollector：return_graph 不再被静默剥离。"""

    adapter = _adapter(searcher=CapturingSearcher())
    result = await adapter.search(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",)),
            options=SearchOptions(
                strategy="atomic",
                return_type="chunk",
                output=SearchOutputOptions(return_graph=True),
            ),
        )
    )
    assert result.graph is not None
    assert result.stats["graph"]["enabled"] is True


async def test_time_and_source_filters_are_forwarded_through_search_scope() -> None:
    searcher = CapturingSearcher()
    adapter = _adapter(searcher=searcher)
    await adapter.search(
        SearchRequest(
            query="q",
            scope=SearchScope(
                data_source_ids=("ds",),
                source_ids=("s1",),
                start_time=datetime(2026, 1, 1, tzinfo=UTC),
            ),
            # Avoid post-filter DB access in this forwarding assertion by selecting no sections.
            options=SearchOptions(strategy="atomic", return_type="chunk"),
        ).model_copy(
            update={
                "scope": SearchScope(
                    data_source_ids=("ds",),
                    source_ids=("missing",),
                    start_time=datetime(2026, 1, 1, tzinfo=UTC),
                )
            }
        )
    )
    scope = searcher.scopes[0]
    assert scope.source_ids == ("missing",)
    assert scope.start_time == datetime(2026, 1, 1)


async def test_source_and_time_scope_are_applied_before_backend_recall() -> None:
    store = QueryCapturingStore()
    session_factory = ScopeSessionFactory(["allowed-chunk"])
    scope_token = set_search_scope(
        RepositorySearchScope(
            data_source_ids=("data-source-a",),
            source_ids=("source-a",),
            source_types=("ARTICLE",),
            start_time=datetime(2026, 1, 1),
            end_time=datetime(2026, 1, 31),
        )
    )
    try:
        await EventVectorRepository(store).search_similar_by_content([1.0, 0.0], k=3)
        await SourceChunkRepository(
            store,
            session_factory=session_factory,
        ).search_by_text("query", data_source_ids=["ds"], size=4)
        await EventEntityRepository(store).score_relations_by_event_ids(
            [1.0, 0.0], event_ids=["event-1"], size=5
        )
    finally:
        reset_search_scope(scope_token)

    assert [collection for collection, _ in store.requests] == [
        "event_vectors_wide",
        "source_chunks",
        "event_entity_vectors",
    ]
    event_fields = _filter_fields(store.requests[0][1].filters)
    chunk_fields = _filter_fields(store.requests[1][1].filters)
    relation_fields = _filter_fields(store.requests[2][1].filters)
    assert {"source_id", "source_type", "start_time", "end_time"} <= event_fields
    assert chunk_fields == {"data_source_id", "source_id", "chunk_id"}
    assert len(session_factory.statements) == 1
    chunk_scope_sql = str(session_factory.statements[0])
    assert "source_chunk.source_type" in chunk_scope_sql
    assert "source_event.start_time" in chunk_scope_sql
    assert "source_event.end_time" in chunk_scope_sql
    assert {"source_id", "source_type"} <= relation_fields
    assert {"start_time", "end_time"}.isdisjoint(relation_fields)


async def test_lite_event_entity_query_uses_128_dimensions() -> None:
    store = QueryCapturingStore()
    vector = [float(index) for index in range(256)]

    await EventEntityRepository(store, storage_mode="lite").score_relations_by_event_ids(
        vector,
        event_ids=["event-1"],
        size=5,
    )

    collection, request = store.requests[0]
    assert collection == "event_entity_vectors"
    assert request.vector == vector[:128]


async def test_creator_scope_is_resolved_and_cannot_be_expanded() -> None:
    class NarrowingResolver:
        async def resolve(self, scope):
            return SearchScope(
                data_source_ids=scope.data_source_ids,
                source_ids=("s1",),
            )

    adapter = _adapter(searcher=CapturingSearcher(), scope_resolver=NarrowingResolver())
    result = await adapter.search(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",), creator_ids=("creator",)),
            options=SearchOptions(strategy="atomic", return_type="chunk"),
        )
    )
    assert [hit.id for hit in result.chunks] == ["c1", "c3"]

    class ExpandingResolver:
        async def resolve(self, scope):
            del scope
            return SearchScope(data_source_ids=("other",))

    adapter = _adapter(searcher=CapturingSearcher(), scope_resolver=ExpandingResolver())
    with pytest.raises(StageInputError, match="不能扩大"):
        await adapter.search(
            SearchRequest(
                query="q",
                scope=SearchScope(data_source_ids=("ds",), creator_ids=("creator",)),
                options=SearchOptions(strategy="atomic", return_type="chunk"),
            )
        )


@pytest.mark.parametrize("restriction", [{"source_ids": ("s1",)}, {"source_types": ("article",)}])
async def test_creator_resolver_cannot_remove_an_input_restriction(restriction) -> None:
    class DroppingResolver:
        async def resolve(self, scope):
            return SearchScope(data_source_ids=scope.data_source_ids)

    adapter = _adapter(searcher=CapturingSearcher(), scope_resolver=DroppingResolver())
    with pytest.raises(StageInputError, match="不能扩大"):
        await adapter.search(
            SearchRequest(
                query="q",
                scope=SearchScope(data_source_ids=("ds",), creator_ids=("c",), **restriction),
                options=SearchOptions(strategy="atomic", return_type="chunk"),
            )
        )


async def test_unsupported_output_options_fail_explicitly() -> None:
    adapter = _adapter(searcher=CapturingSearcher())
    with pytest.raises(UnknownSearchStrategyError):
        await adapter.search(
            SearchRequest(
                query="q",
                scope=SearchScope(data_source_ids=("ds",)),
                options=SearchOptions(strategy="unknown_strategy"),
            )
        )


def _atomic_llm_rank_setup(llm, *, include_thought: bool):
    from aimlab.sag.core.prompt.manager import PromptManager
    from aimlab.sag.modules.search.base import _SearchExecutionState

    executor = AtomicSearchExecutor(
        repositories=SimpleNamespace(),
        embedding=AtomicEmbedding(),
        llm=llm,
        prompts=PromptManager(language="zh"),
    )
    plan = SearchPlanResolver(SearchProfileRegistry.with_builtins()).resolve(
        SearchOptions(
            strategy="atomic",
            ranking=RankingOptions(llm_include_thought_process=include_thought),
        )
    )
    return executor, plan, _SearchExecutionState()


async def test_atomic_rerank_always_requests_thought_process() -> None:
    """atomic 始终走 llm_rank_events_cot_atomic：schema 必须带 thought_process，
    llm_include_thought_process 开关不再影响模板选择（仅影响日志输出）。
    """

    class CapturingLLM:
        def __init__(self) -> None:
            self.messages = []
            self.schema = None

        async def chat_with_schema(self, messages, response_schema, **kwargs):
            del kwargs
            self.messages = messages
            self.schema = response_schema
            return {
                "thought_process": "t",
                "useful_relations": [f"[{index}] relation {index}" for index in range(2)],
            }

    for include_thought in (False, True):
        llm = CapturingLLM()
        executor, plan, state = _atomic_llm_rank_setup(llm, include_thought=include_thought)
        event_ids = [f"event-{index}" for index in range(5)]
        records = {
            event_id: {"event_id": event_id, "content": f"relation {index}"}
            for index, event_id in enumerate(event_ids)
        }
        ranked, scores = await executor._llm_rank("q", event_ids, records, plan, state)

        assert "thought_process" in llm.schema["required"], f"include_thought={include_thought}"
        assert "useful_relations" in llm.schema["required"], f"include_thought={include_thought}"
        assert ranked == ["event-0", "event-1"]
        assert scores == {}


async def test_atomic_rerank_preserves_complete_relation_text() -> None:
    """Atomic benchmark compatibility keeps relation text untruncated."""

    class CapturingLLM:
        def __init__(self) -> None:
            self.messages = []

        async def chat_with_schema(self, messages, response_schema, **kwargs):
            del response_schema, kwargs
            self.messages = messages
            return {"thought_process": "t", "useful_relations": ["[0]"]}

    llm = CapturingLLM()
    executor, plan, state = _atomic_llm_rank_setup(llm, include_thought=False)
    content = "relation-prefix-" + "x" * 2500 + "-relation-tail"

    await executor._llm_rank(
        "q",
        ["event-0"],
        {"event-0": {"event_id": "event-0", "content": content}},
        plan,
        state,
    )

    rendered = "\n".join(str(message.content) for message in llm.messages)
    assert "-relation-tail" in rendered


class FetchRelationStore:
    provider = "es"

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    async def fetch_relation_vectors(self, index, *, filters=None, size=10000):
        del index, filters
        return self.rows


async def test_score_relations_by_event_ids_uses_cosine_rank_on_fetched_vectors() -> None:
    store = FetchRelationStore(
        [
            {"event_id": "e1", "entity_id": "k1", "vector": [1.0, 0.0, 0.0]},
            {"event_id": "e1", "entity_id": "k2", "vector": [1.0, 1.0, 0.0]},
            {"event_id": "e1", "entity_id": "k3", "vector": [0.0, 1.0, 0.0]},
            {"event_id": "e1", "entity_id": "k4", "vector": [1.0, 0.0]},  # 维度不符 → 丢弃
            {"event_id": "e1", "entity_id": "k5"},  # 无向量 → 丢弃
        ]
    )
    rows = await EventEntityRepository(store).score_relations_by_event_ids(
        [1.0, 0.0, 0.0],
        event_ids=["e1"],
        size=2,
    )

    assert [row["entity_id"] for row in rows] == ["k1", "k2"]
    assert rows[0]["score"] == pytest.approx(1.0)
    assert rows[1]["score"] == pytest.approx(0.8535534, abs=1e-6)
    assert set(rows[0]) == {"event_id", "entity_id", "score"}


async def test_score_relations_by_event_ids_parses_text_vectors() -> None:
    store = FetchRelationStore(
        [
            {"event_id": "e1", "entity_id": "k1", "vector": "[1.0, 0.0, 0.0]"},  # pgvector 文本
            {"event_id": "e1", "entity_id": "k2", "vector": [0.0, 1.0, 0.0]},
            {"event_id": "e1", "entity_id": "k3", "vector": "[not-a-vector]"},  # 解析失败 → 丢弃
        ]
    )
    rows = await EventEntityRepository(store).score_relations_by_event_ids(
        [1.0, 0.0, 0.0],
        event_ids=["e1"],
        size=5,
    )

    assert [row["entity_id"] for row in rows] == ["k1", "k2"]
    assert rows[0]["score"] == pytest.approx(1.0)


async def test_fetch_relation_vectors_builds_es_query_shape() -> None:
    class FakeESClient:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        async def search(self, **kwargs) -> dict:
            self.calls.append(kwargs)
            return {
                "hits": [
                    {
                        "source": {
                            "event_id": "e1",
                            "entity_id": "k1",
                            "vector": [1.0, 0.0],
                            "source_id": "s1",
                        }
                    },
                    {"source": {"event_id": "e2", "entity_id": "k2", "vector": [0.0, 1.0]}},
                    {"source": {"event_id": "e3"}},  # 缺 entity_id → 丢弃
                    {"source": {}},  # 空 → 丢弃
                ]
            }

    fake = FakeESClient()
    store = ESVectorStore()
    store._client = fake

    filters = Filter.all(
        Filter.one_of("event_id", ["e1", "e2", "e3"]),
        Filter.negate(Filter.one_of("entity_id", ["kX"])),
    )
    rows = await store.fetch_relation_vectors("event_entity_vectors", filters=filters, size=200)

    assert rows == [
        {"event_id": "e1", "entity_id": "k1", "vector": [1.0, 0.0]},
        {"event_id": "e2", "entity_id": "k2", "vector": [0.0, 1.0]},
    ]
    call = fake.calls[0]
    assert call["index"] == "event_entity_vectors"
    assert call["size"] == 200
    assert call["sort"] == [{"_doc": "asc"}]
    assert call["_source"] == {
        "includes": [
            "event_id",
            "entity_id",
            "vector",
            "data_source_id",
            "source_id",
            "generation_id",
        ]
    }
    assert call["return_full_response"] is True
    bool_filter = call["query"]["bool"]["filter"]
    assert {"terms": {"event_id": ["e1", "e2", "e3"]}} in bool_filter
    assert {"bool": {"must_not": [{"terms": {"entity_id": ["kX"]}}]}} in bool_filter


@pytest.mark.parametrize("store_cls", [LanceDBVectorStore, PgVectorStoreAdapter])
async def test_non_es_fetch_relation_vectors_projects_vector(store_cls) -> None:
    class FakeRaw:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        async def search(self, **kwargs) -> dict:
            self.calls.append(kwargs)
            return {
                "hits": [
                    {"source": {"event_id": "e1", "entity_id": "k1", "vector": [1.0, 0.0]}},
                    {"source": {"event_id": "e2", "entity_id": "k2", "vector": [0.0, 1.0]}},
                    {"source": {"event_id": "e3"}},  # 缺 entity_id → 丢弃
                    {"source": {}},  # 空 → 丢弃
                ]
            }

    fake = FakeRaw()
    store = store_cls()
    store._client = fake

    filters = Filter.all(
        Filter.one_of("event_id", ["e1", "e2", "e3"]),
        Filter.negate(Filter.one_of("entity_id", ["kX"])),
    )
    rows = await store.fetch_relation_vectors("event_entity_vectors", filters=filters, size=300)

    assert rows == [
        {"event_id": "e1", "entity_id": "k1", "vector": [1.0, 0.0]},
        {"event_id": "e2", "entity_id": "k2", "vector": [0.0, 1.0]},
    ]
    call = fake.calls[0]
    assert call["index"] == "event_entity_vectors"
    assert call["size"] == 300
    assert call["include_vector"] is True
    assert call["return_full_response"] is True
    bool_filter = call["query"]["bool"]["filter"]
    assert {"terms": {"event_id": ["e1", "e2", "e3"]}} in bool_filter
    assert {"bool": {"must_not": [{"terms": {"entity_id": ["kX"]}}]}} in bool_filter


async def test_atomic_executor_forwards_structured_output_mode_to_the_model() -> None:
    # 请求级 structured_output_mode 进入 plan，再由 base._llm_rank / _extract_entities
    # 原样透传给 chat_with_schema。
    searcher = CapturingSearcher()
    adapter = _adapter(searcher=searcher)
    plan = adapter.orchestrator.resolver.resolve(
        SearchOptions(strategy="atomic", structured_output_mode="prompt_only")
    )
    spec = adapter.orchestrator.executors.get(plan.executor)
    assert isinstance(spec.executor, AtomicSearchExecutor)
    assert plan.structured_output_mode == "prompt_only"

    await adapter.search(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",)),
            options=SearchOptions(strategy="atomic", structured_output_mode="prompt_only"),
        )
    )
    assert searcher.llm.calls
    assert all(call["structured_output_mode"] == "prompt_only" for call in searcher.llm.calls)
