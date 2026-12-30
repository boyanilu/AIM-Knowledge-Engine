from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from aimlab.sag.core.storage.repositories.search_scope import get_search_scope
from aimlab.sag.exceptions import AITransientError, LLMStructuredOutputError
from aimlab.sag.modules.search.planning import SearchPlanResolver
from aimlab.sag.modules.search.production import ProductionSearchExecutor
from aimlab.sag.modules.search.registry import SearchProfileRegistry
from aimlab.sag.pipeline import (
    EntityRecallOptions,
    GraphSearchOptions,
    QueryProcessingOptions,
    RankingOptions,
    RecallOptions,
    SearchOptions,
    SearchOutputOptions,
    SearchRequest,
    SearchScope,
    SelectionOptions,
)

EVENTS = {
    "event-direct": {
        "event_id": "event-direct",
        "data_source_id": "ds",
        "source_id": "source",
        "chunk_id": "chunk-direct",
        "title": "Direct",
        "content": "Direct event",
    },
    "event-route": {
        "event_id": "event-route",
        "data_source_id": "ds",
        "source_id": "source",
        "chunk_id": "chunk-route",
        "title": "Route",
        "content": "Entity-routed event",
    },
    "event-shared": {
        "event_id": "event-shared",
        "data_source_id": "ds",
        "source_id": "source",
        "chunk_id": "chunk-shared",
        "title": "Shared",
        "content": "Recalled by both routes",
    },
    "event-expanded": {
        "event_id": "event-expanded",
        "data_source_id": "ds",
        "source_id": "source",
        "chunk_id": "chunk-expanded",
        "title": "Expanded",
        "content": "Graph-expanded event",
    },
}


class FakeEmbedding:
    def __init__(self) -> None:
        self.generate_calls: list[str] = []
        self.batch_calls: list[list[str]] = []

    async def generate(self, text: str) -> list[float]:
        self.generate_calls.append(text)
        return [1.0, 0.0]

    async def batch_generate(self, texts: list[str]) -> list[list[float]]:
        self.batch_calls.append(texts)
        return [[1.0, 0.0] for _ in texts]


class FakeEntities:
    async def search_by_query_bm25(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [{"entity_id": "entity-seed", "name": "Acme", "score": 0.95}]

    async def search_similar(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [{"entity_id": "entity-seed", "name": "Acme", "score": 0.92}]

    async def search_similar_batch(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return []

    async def get_entities_by_ids(
        self, entity_ids: list[str], **kwargs: Any
    ) -> list[dict[str, Any]]:
        return [
            {"entity_id": entity_id, "name": entity_id, "description": "hydrated"}
            for entity_id in entity_ids
        ]


@dataclass
class FakeEvents:
    direct_rows: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {**EVENTS["event-direct"], "score": 0.9},
            {**EVENTS["event-shared"], "score": 0.8},
        ]
    )
    scores: dict[str, float] = field(
        default_factory=lambda: {
            "event-direct": 0.9,
            "event-shared": 0.8,
            "event-route": 0.7,
            "event-expanded": 0.75,
        }
    )
    score_requests: list[tuple[str, ...]] = field(default_factory=list)
    scope_requests: list[tuple[str, ...]] = field(default_factory=list)

    async def search_similar_by_content(
        self, query_vector: list[float], **kwargs: Any
    ) -> list[dict[str, Any]]:
        del query_vector
        scope = get_search_scope()
        self.scope_requests.append(scope.data_source_ids if scope else ())
        event_ids = kwargs.get("event_ids")
        if event_ids is None:
            return list(self.direct_rows)
        requested = tuple(event_ids)
        self.score_requests.append(requested)
        excluded = set(kwargs.get("exclude_event_ids") or ())
        return [
            {**EVENTS[event_id], "score": self.scores[event_id]}
            for event_id in requested
            if event_id in self.scores and event_id not in excluded
        ]

    async def search_bm25_by_text(
        self,
        query: str,
        event_ids: list[str],
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del query, kwargs
        order = ["event-route", "event-direct", "event-shared", "event-expanded"]
        return [{"event_id": event_id, "score": 1.0} for event_id in order if event_id in event_ids]

    async def get_events_by_ids(self, event_ids: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        records = dict(EVENTS)
        records.update(
            {
                str(row["event_id"]): {key: value for key, value in row.items() if key != "score"}
                for row in self.direct_rows
            }
        )
        return [records[event_id] for event_id in event_ids if event_id in records]

    async def get_events_by_chunk_ids(
        self, chunk_ids: list[str], **kwargs: Any
    ) -> list[dict[str, Any]]:
        del kwargs
        records = dict(EVENTS)
        records.update(
            {
                str(row["event_id"]): {key: value for key, value in row.items() if key != "score"}
                for row in self.direct_rows
            }
        )
        wanted = set(chunk_ids)
        return [row for row in records.values() if row.get("chunk_id") in wanted]


class FakeRelations:
    def __init__(self, *, expand: bool = False) -> None:
        self.expand = expand
        self.score_calls: list[tuple[str, ...]] = []

    async def get_relations_by_entity_ids_limited(
        self,
        entity_ids: list[str],
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        rows: list[dict[str, Any]] = []
        if "entity-seed" in entity_ids:
            rows.extend(
                [
                    {
                        "event_id": "event-route",
                        "entity_id": "entity-seed",
                        "description": "seed relation",
                        "score": 0.85,
                    },
                    {
                        "event_id": "event-shared",
                        "entity_id": "entity-seed",
                        "description": "shared relation",
                        "score": 0.8,
                    },
                ]
            )
        if self.expand and "entity-expanded" in entity_ids:
            rows.append(
                {
                    "event_id": "event-expanded",
                    "entity_id": "entity-expanded",
                    "description": "expanded relation",
                    "score": 0.88,
                }
            )
        return rows

    async def score_relations_by_event_ids(
        self,
        query_vector: list[float],
        event_ids: list[str],
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del query_vector, kwargs
        self.score_calls.append(tuple(event_ids))
        if not self.expand or "event-direct" not in event_ids:
            return []
        return [
            {
                "event_id": "event-direct",
                "entity_id": "entity-expanded",
                "description": "expansion bridge",
                "score": 0.9,
            }
        ]


class FakeChunks:
    def __init__(
        self,
        *,
        storage_mode: str = "normal",
        similar_rows: list[dict[str, Any]] | None = None,
    ) -> None:
        self.storage_mode = storage_mode
        self.similar_rows = similar_rows or []

    async def search_similar_by_content(
        self, query_vector: list[float], **kwargs: Any
    ) -> list[dict[str, Any]]:
        del query_vector, kwargs
        return self.similar_rows

    async def get_chunks_by_ids(self, chunk_ids: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        return [
            {
                "chunk_id": chunk_id,
                "source_id": "source",
                "data_source_id": "ds",
                "heading": chunk_id,
                "content": f"content for {chunk_id}",
            }
            for chunk_id in chunk_ids
        ]


class FakeRerank:
    def __init__(self, response: list[dict[str, Any]] | None = None) -> None:
        self.response = response

    async def rerank(
        self, query: str, documents: list[dict[str, str]], **kwargs: Any
    ) -> list[dict[str, Any]]:
        del query, kwargs
        if self.response is not None:
            return self.response
        score_by_id = {
            "event-expanded": 0.99,
            "event-shared": 0.85,
            "event-direct": 0.75,
            "event-route": 0.65,
        }
        return [
            {"id": document["id"], "score": score_by_id[document["id"]]} for document in documents
        ]


class FakeLLM:
    def __init__(self, response: dict[str, Any] | None = None) -> None:
        self.response = response or {"results": []}

    async def chat_with_schema(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        schema = kwargs.get("response_schema") or (args[1] if len(args) > 1 else {})
        required = (schema or {}).get("required") or ()
        if "named_entities" in required and "named_entities" not in self.response:
            return {"named_entities": ["Acme"]}
        return self.response


class FakeJev:
    """按 id 到指定分数的 Jev 客户端替身;记录收到的 documents 供断言。"""

    def __init__(
        self,
        scores: dict[str, float] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.scores = scores or {}
        self.error = error
        self.received_documents: list[list[dict[str, str]]] = []

    async def score(
        self,
        query: str,
        documents: list[dict[str, str]],
        *,
        top_k: int | None = None,
        threshold: float = 0.0,
    ) -> list[dict[str, Any]]:
        del query, top_k, threshold
        self.received_documents.append(documents)
        if self.error is not None:
            raise self.error
        return [
            {"id": document["id"], "score": self.scores[document["id"]]}
            for document in documents
            if document["id"] in self.scores
        ]


class FakePrompts:
    def get_template_config(self, name: str) -> dict[str, Any]:
        return {"version": "test", "template": "{query}", "variables": ["query"]}

    def render(self, name: str, **kwargs: Any) -> str:
        del name
        return str(kwargs)


def _request(options: SearchOptions) -> SearchRequest:
    return SearchRequest(
        query="Who funded Acme?",
        scope=SearchScope(data_source_ids=("ds",)),
        options=options,
    )


def _plan(options: SearchOptions, *, pool_size: int | None = 0):
    if "candidate_pool_size" not in options.recall.model_fields_set:
        options = options.model_copy(
            update={"recall": options.recall.model_copy(update={"candidate_pool_size": pool_size})}
        )
    return SearchPlanResolver(SearchProfileRegistry.with_builtins()).resolve(options)


def _executor(
    *,
    events: Any = None,
    relations: Any = None,
    rerank: FakeRerank | None = None,
    llm: FakeLLM | None = None,
    chunks: FakeChunks | None = None,
    entities: Any = None,
    jev: FakeJev | None = None,
) -> tuple[ProductionSearchExecutor, FakeEmbedding, Any, Any]:
    embedding = FakeEmbedding()
    event_repo = events or FakeEvents()
    relation_repo = relations or FakeRelations()
    repositories = SimpleNamespace(
        entities=entities or FakeEntities(),
        events=event_repo,
        event_entities=relation_repo,
        source_chunks=chunks or FakeChunks(),
    )
    executor = ProductionSearchExecutor(
        repositories=repositories,
        embedding=embedding,
        llm=llm or FakeLLM(),
        rerank=rerank or FakeRerank(),
        jev=jev,
        prompts=FakePrompts(),
    )
    return executor, embedding, event_repo, relation_repo


def test_dual_recall_reuses_event_scores_and_returns_answer_paths() -> None:
    options = SearchOptions(
        strategy="pruned_expand_rff",
        top_k=3,
        output=SearchOutputOptions(return_graph=True, return_paths=True),
    )
    executor, embedding, events, _ = _executor()

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert {hit.id for hit in result.events} == {
        "event-direct",
        "event-route",
        "event-shared",
    }
    assert embedding.generate_calls == ["Who funded Acme?"]
    assert events.score_requests == [("event-route",)]
    assert events.scope_requests
    assert all(scope == ("ds",) for scope in events.scope_requests)
    assert result.stats["recall"]["event_vector"]["candidate_count"] == 2
    assert result.stats["recall"]["entity_event"]["candidate_count"] == 2
    assert result.stats["ranking"]["method"] == "rrf"
    assert result.graph is not None
    node_ids = {node.id for node in result.graph.nodes}
    assert all(clue.from_id in node_ids and clue.to_id in node_ids for clue in result.graph.clues)
    assert result.paths is not None
    assert len(result.paths.shortest_paths["event-direct"]) == 1
    assert len(result.paths.shortest_paths["event-route"]) == 2
    assert len(result.paths.shortest_paths["event-shared"]) == 1
    assert len(result.paths.longest_paths["event-shared"]) == 2


def test_execute_emits_search_stage_summaries(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="aimlab.sag.search.production")
    options = SearchOptions(strategy="pruned_expand_rff", top_k=3)
    executor, _, _, _ = _executor()
    request = _request(options)

    asyncio.run(executor.execute(request, _plan(options)))

    messages = [record.getMessage() for record in caplog.records]
    assert any("[PRODUCTION] 开始搜索" in message for message in messages)
    assert any("data_sources=1" in message for message in messages)
    assert any("[PRODUCTION][查询处理]" in message for message in messages)
    assert any("[PRODUCTION][召回]" in message for message in messages)
    assert any("[PRODUCTION][排序]" in message for message in messages)
    assert any("[PRODUCTION] 搜索完成" in message for message in messages)
    rendered = "\n".join(messages)
    assert request.query not in rendered
    assert "('ds',)" not in rendered


def test_graph_expansion_is_ranked_and_retains_a_query_reachable_path() -> None:
    options = SearchOptions(
        strategy="pruned_expand_rerank",
        top_k=4,
        output=SearchOutputOptions(return_graph=True, return_paths=True),
    )
    executor, _, _, relations = _executor(
        relations=FakeRelations(expand=True),
        llm=FakeLLM(response={"named_entities": ["Acme"]}),
    )

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert result.events[0].id == "event-expanded"
    assert relations.score_calls
    assert "event-direct" in relations.score_calls[0]
    assert result.paths is not None
    assert len(result.paths.shortest_paths["event-expanded"]) == 3
    assert result.stats["recall"]["graph"]["candidate_count"] == 1
    assert result.stats["ranking"] == {"method": "rerank", "fallback_reason": None}


def test_invalid_rerank_output_falls_back_to_vector_scores() -> None:
    options = SearchOptions(
        strategy="pruned_expand_rerank",
        top_k=2,
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
    )
    executor, _, _, _ = _executor(rerank=FakeRerank(response=[{"id": "unknown", "score": 0.9}]))

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert [hit.id for hit in result.events] == ["event-direct", "event-shared"]
    assert str(result.stats["ranking"]["fallback_reason"]).startswith("invalid_model_output:")


def test_jev_rank_orders_by_jev_scores_and_sends_local_ordinals() -> None:
    # 候选经粗排后为 2 篇;JEV 给出与发送顺序不同的序,断言最终顺序由 JEV 分决定。
    jev = FakeJev(scores={"0": 0.4, "1": 0.9})
    options = SearchOptions(
        strategy="pruned_expand_jev",
        top_k=3,
        return_type="event",
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
    )
    executor, _, _, _ = _executor(jev=jev)

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert result.stats["ranking"] == {"method": "jev", "fallback_reason": None}
    assert len(jev.received_documents) == 1
    # 只发局内序号,不发持久 event_id
    sent_ids = [doc["id"] for doc in jev.received_documents[0]]
    assert sent_ids == ["0", "1"]
    assert all("event-" not in doc["id"] for doc in jev.received_documents[0])
    # 每篇正文是 title + "\n" + content
    texts = [doc["text"] for doc in jev.received_documents[0]]
    assert set(texts) == {"Direct\nDirect event", "Shared\nRecalled by both routes"}
    # JEV 分 1 高于 0,排第一的是 content 为 Shared 的事件(发送序 1)
    ranked_ids = [hit.id for hit in result.events]
    assert ranked_ids[0] == "event-shared"
    assert ranked_ids[1] == "event-direct"
    # metadata.scores 带 jev 键,且值来自 JEV 替身
    jev_scores = {
        hit.id: hit.metadata["scores"]["jev"]
        for hit in result.events
        if "jev" in hit.metadata["scores"]
    }
    assert len(jev_scores) == len(result.events)
    assert set(jev_scores.values()) == {0.4, 0.9}


def test_jev_failure_propagates_without_fallback() -> None:
    class _Boom(Exception):
        pass

    options = SearchOptions(
        strategy="pruned_expand_jev",
        top_k=2,
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
    )
    executor, _, _, _ = _executor(jev=FakeJev(error=_Boom("jev upstream down")))

    with pytest.raises(_Boom, match="jev upstream down"):
        asyncio.run(executor.execute(_request(options), _plan(options)))


def _jev_options(**ranking: Any) -> SearchOptions:
    options = SearchOptions(
        strategy="pruned_expand_jev",
        top_k=2,
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
    )
    return options.model_copy(update={"ranking": options.ranking.model_copy(update=ranking)})


def test_jev_ai_error_propagates_by_default_with_search_context() -> None:
    # JEV 失败抛 AITransientError 时默认原样上抛,
    # 且错误码不能被子类实例上抛时洗掉,并补上搜索阶段的上下文供定位。
    error = AITransientError("jev 上游 503", provider="jev")
    options = _jev_options()
    executor, _, _, _ = _executor(jev=FakeJev(error=error))

    with pytest.raises(AITransientError) as excinfo:
        asyncio.run(executor.execute(_request(options), _plan(options)))

    raised = excinfo.value
    assert raised is error
    assert raised.code == "sag.ai.transient"
    assert raised.retryable is True
    assert raised.provider == "jev"
    assert raised.stage == "search"
    assert raised.operation == "jev_rank"
    assert raised.details["candidate_count"] == 2
    assert raised.details["elapsed_seconds"] >= 0


def test_jev_ai_error_falls_back_to_coarse_order_when_configured() -> None:
    # 同一个失败在 on_timeout="fallback_to_score" 下不再上抛,退回粗排顺序,
    # 并在 stats 里留下错误码,便于事后看出降级的原因。
    error = AITransientError("jev 上游 503", provider="jev")
    options = _jev_options(on_timeout="fallback_to_score")
    executor, _, _, _ = _executor(jev=FakeJev(error=error))

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert result.stats["ranking"]["method"] == "jev"
    assert result.stats["ranking"]["fallback_reason"] == "sag.ai.transient"
    assert result.events


def test_jev_rank_timeout_propagates_by_default_and_cancels_scoring() -> None:
    # JEV 客户端比 profile 的 timeout_seconds 慢时,整次精排要被 wait_for 掐断。
    # 若 jev_fast 的 timeout_seconds 退回 None,wait_for 会无限等待,此用例会挂住。
    class _HangingJev(FakeJev):
        cancelled = False

        async def score(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            del args, kwargs
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            return []

    # 下限是 0.1(见 RankingOptions.timeout_seconds 的 ge=0.1)
    options = _jev_options(timeout_seconds=0.1)
    jev = _HangingJev()
    executor, _, _, _ = _executor(jev=jev)

    with pytest.raises(TimeoutError):
        asyncio.run(executor.execute(_request(options), _plan(options)))

    assert jev.cancelled


def test_jev_http_timeout_propagates_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    import aiohttp

    from aimlab.sag.core.ai.jev import JevClient

    def timeout(*args: Any, **kwargs: Any) -> Any:
        raise TimeoutError("HTTP request timed out")

    monkeypatch.setattr(aiohttp.ClientSession, "post", timeout)
    options = _jev_options()
    executor, _, _, _ = _executor()
    executor.jev = JevClient(
        model="jev-test",
        endpoint="https://jev.test/score",
        api_key="test-key",
        max_retries=0,
    )

    with pytest.raises(AITransientError, match="超时") as excinfo:
        asyncio.run(executor.execute(_request(options), _plan(options)))

    assert excinfo.value.provider == "jev"
    assert excinfo.value.stage == "search"
    assert excinfo.value.operation == "jev_rank"


def test_invalid_llm_rank_output_falls_back_to_vector_scores() -> None:
    options = SearchOptions(
        strategy="pruned_expand_llm",
        top_k=2,
        query=QueryProcessingOptions(
            rewrite=False,
            entity_extraction="disabled",
            max_rewrites=0,
        ),
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
        ranking=RankingOptions(
            method="llm",
            llm_prompt_name="llm_rank_events",
            on_timeout="fallback_to_score",
        ),
    )
    executor, _, _, _ = _executor(llm=FakeLLM(response={"results": [{"index": 99, "score": 0.9}]}))

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert [hit.id for hit in result.events] == ["event-direct", "event-shared"]
    assert "LLM rank index 越界" in str(result.stats["ranking"]["fallback_reason"])


def test_single_llm_rank_candidate_skips_model_and_keeps_recall_score() -> None:
    class FailIfCalledLLM:
        async def chat_with_schema(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            del args, kwargs
            raise AssertionError("singleton ranking must not call the model")

    options = SearchOptions(
        strategy="pruned_expand_llm",
        top_k=2,
        query=QueryProcessingOptions(
            rewrite=False,
            entity_extraction="disabled",
            max_rewrites=0,
        ),
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
        ranking=RankingOptions(
            method="llm",
            llm_prompt_name="llm_rank_events",
            on_timeout="fallback_to_score",
        ),
    )
    events = FakeEvents(direct_rows=[{**EVENTS["event-direct"], "score": 0.9}])
    executor, _, _, _ = _executor(events=events, llm=FailIfCalledLLM())  # type: ignore[arg-type]

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert [hit.id for hit in result.events] == ["event-direct"]
    assert result.events[0].score == 0.9
    assert result.stats["ranking"] == {"method": "llm", "fallback_reason": None}


def test_query_rewrite_reuses_extracted_entities_and_keeps_origin_path() -> None:
    options = SearchOptions(
        strategy="pruned_expand_llm",
        top_k=2,
        query=QueryProcessingOptions(
            rewrite=True,
            entity_extraction="rewrite",
            max_rewrites=1,
        ),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
        ranking=RankingOptions(method="vector"),
        output=SearchOutputOptions(return_graph=True, return_paths=True),
    )
    executor, embedding, _, _ = _executor(
        llm=FakeLLM(
            response={
                "rewritten_query": "Acme funding investors",
                "entities": ["Acme", "Acme"],
            }
        )
    )

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert result.query == "Acme funding investors"
    assert result.original_query == "Who funded Acme?"
    assert result.rewritten_query == "Acme funding investors"
    assert embedding.generate_calls == ["Acme funding investors"]
    assert embedding.batch_calls == [["Acme"]]
    assert result.graph is not None
    assert {node.content for node in result.graph.nodes if node.type == "query"} == {
        "Who funded Acme?",
        "Acme funding investors",
    }
    assert result.paths is not None
    assert len(result.paths.shortest_paths["event-direct"]) == 2
    assert result.stats["prompts"] == {"rewrite_and_extract_entities": "test"}


def test_independent_ner_deduplicates_names_before_batch_embedding() -> None:
    options = SearchOptions(
        strategy="pruned_expand_llm",
        query=QueryProcessingOptions(
            rewrite=False,
            entity_extraction="llm",
            max_rewrites=0,
        ),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
        ranking=RankingOptions(method="vector"),
    )
    executor, embedding, _, _ = _executor(
        llm=FakeLLM(response={"named_entities": ["Acme", "Acme", "Beta", ""]})
    )

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert result.rewritten_query is None
    assert embedding.batch_calls == [["Acme", "Beta"]]
    assert result.stats["prompts"] == {"extract_named_entities": "test"}


def test_invalid_ner_output_degrades_to_direct_recall() -> None:
    class InvalidNerLLM:
        async def chat_with_schema(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            del args, kwargs
            raise LLMStructuredOutputError(code="schema_required", path="$")

    options = SearchOptions(
        strategy="pruned_expand_llm",
        top_k=2,
        query=QueryProcessingOptions(
            rewrite=False,
            entity_extraction="llm",
            max_rewrites=0,
        ),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
        ranking=RankingOptions(method="vector"),
    )
    executor, embedding, _, _ = _executor(llm=InvalidNerLLM())  # type: ignore[arg-type]

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert [hit.id for hit in result.events] == ["event-direct", "event-shared"]
    assert embedding.batch_calls == []
    assert result.stats["query"] == {"fallback_reason": "entity_extraction_invalid_model_output"}


def test_invalid_rewrite_entity_name_is_not_silently_swallowed() -> None:
    options = SearchOptions(
        strategy="pruned_expand_llm",
        query=QueryProcessingOptions(
            rewrite=True,
            entity_extraction="rewrite",
            max_rewrites=1,
        ),
    )
    executor, _, _, _ = _executor(
        llm=FakeLLM(
            response={
                "rewritten_query": "Acme funding",
                "entities": ["   "],
            }
        )
    )

    with pytest.raises(ValueError, match="entity name"):
        asyncio.run(executor.execute(_request(options), _plan(options)))


@pytest.mark.parametrize(
    "scenario", ["timely", "fallback_to_score", "late_result", "error", "cancel"]
)
async def test_llm_rank_observes_deadline_and_cleans_up(scenario, monkeypatch):
    started, stopped = asyncio.Event(), asyncio.Event()
    model = FakeLLM()
    timeout = 5 if scenario in {"timely", "cancel"} else 0.1

    async def rank(messages, **kwargs):
        assert 0 < kwargs["timeout"] <= timeout
        started.set()
        try:
            if scenario != "timely":
                await asyncio.Event().wait()
            return {"useful_relations": [1, 0]}
        except asyncio.CancelledError:
            if scenario == "late_result":
                return {"useful_relations": [1, 0]}
            raise
        finally:
            await asyncio.sleep(0)
            stopped.set()

    monkeypatch.setattr(model, "chat_with_schema", rank)
    options = SearchOptions(
        strategy="pruned_expand_llm",
        top_k=2,
        query=QueryProcessingOptions(entity_extraction="disabled"),
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False),
        ranking=RankingOptions(
            timeout_seconds=timeout,
            on_timeout="error" if scenario == "error" else "fallback_to_score",
        ),
    )
    executor, *_ = _executor(llm=model)
    async with asyncio.timeout(10):
        task = asyncio.create_task(executor.execute(_request(options), _plan(options)))
        if scenario == "cancel":
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif scenario == "error":
            with pytest.raises(TimeoutError):
                await task
        else:
            result = await task
            ids = [hit.id for hit in result.events]
            reason = result.stats["ranking"]["fallback_reason"]
            if scenario == "timely":
                assert ids == ["event-shared", "event-direct"]
                assert reason is None
            else:
                assert ids == ["event-direct", "event-shared"]
                assert reason == "ranking_timeout"
    assert started.is_set() and stopped.is_set()


@pytest.mark.parametrize("enabled", [False, True])
async def test_selection_instructions_only_reach_the_bounded_rank_call(enabled, monkeypatch):
    prompt = "ONLY_ITEM_1 {literal}"
    calls = []
    model = FakeLLM()

    async def select(messages, response_schema, **kwargs):
        calls.append((messages, response_schema, kwargs))
        if "named_entities" in response_schema["properties"]:
            return {"named_entities": []}
        return {"useful_relations": [0]}

    monkeypatch.setattr(model, "chat_with_schema", select)
    options = SearchOptions(
        strategy="pruned_expand_llm",
        top_k=2,
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False),
        selection=SelectionOptions(
            enabled=enabled, max_candidates=1, custom_prompt=prompt if enabled else None
        ),
    )
    executor, *_ = _executor(llm=model)
    result = await executor.execute(_request(options), _plan(options))
    assert [hit.id for hit in result.events] == ["event-direct"]
    (ner, _, _), (ranking, schema, kwargs) = calls
    assert prompt not in str(ner)
    assert (prompt in ranking[-1].content) is enabled
    assert "Direct event" in ranking[-1].content
    assert ("Recalled by both routes" in ranking[-1].content) is not enabled
    assert schema["required"] == ["useful_relations"]
    assert schema["properties"]["useful_relations"]["maxItems"] == (1 if enabled else 2)
    assert kwargs["structured_output_mode"] == options.structured_output_mode
    assert 0 < kwargs["timeout"] <= 60


def test_valid_llm_rank_and_relation_selection_return_model_order() -> None:
    base = {
        "strategy": "pruned_expand_llm",
        "top_k": 2,
        "recall": RecallOptions(entity=EntityRecallOptions(enabled=False)),
        "graph": GraphSearchOptions(enabled=False, max_hops=0),
    }
    rank_options = SearchOptions(
        **base,
        ranking=RankingOptions(
            method="llm",
            llm_prompt_name="llm_rank_events",
            on_timeout="fallback_to_score",
        ),
    )
    rank_executor, _, _, _ = _executor(
        llm=FakeLLM(
            response={
                "results": [
                    {"index": 1, "score": 0.95},
                    {"index": 0, "score": 0.8},
                ]
            }
        )
    )
    selected_options = SearchOptions(
        **base,
        ranking=RankingOptions(
            method="llm",
            llm_prompt_name="select_useful_relations_local",
            on_timeout="fallback_to_score",
        ),
    )
    selected_executor, _, _, _ = _executor(llm=FakeLLM(response={"useful_relations": [1, 0]}))

    ranked = asyncio.run(rank_executor.execute(_request(rank_options), _plan(rank_options)))
    selected = asyncio.run(
        selected_executor.execute(_request(selected_options), _plan(selected_options))
    )

    assert [hit.id for hit in ranked.events] == ["event-shared", "event-direct"]
    assert [hit.id for hit in selected.events] == ["event-shared", "event-direct"]
    # 打分契约带 LLM 分数；名次挑选契约不产分，score 为 None。
    assert [hit.score for hit in ranked.events] == [0.95, 0.8]
    assert [hit.score for hit in selected.events] == [None, None]
    assert all("score_source" not in hit.metadata for hit in ranked.events)
    assert all(hit.metadata["score_source"] == "llm" for hit in selected.events)
    assert [hit.metadata["vector_score"] for hit in selected.events] == [0.8, 0.9]
    assert ranked.stats["ranking"]["fallback_reason"] is None
    assert selected.stats["ranking"]["fallback_reason"] is None
    assert selected.stats["prompts"] == {
        "extract_named_entities": "test",
        "select_useful_relations_local": "test",
    }


def test_concurrent_calls_on_one_executor_keep_request_state_isolated() -> None:
    options = SearchOptions(
        strategy="pruned_expand_rff",
        top_k=1,
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        output=SearchOutputOptions(return_graph=True),
    )
    executor, _, _, _ = _executor()

    async def run_all():
        requests = [
            SearchRequest(
                query=f"query-{index}",
                scope=SearchScope(data_source_ids=("ds",)),
                options=options,
            )
            for index in range(20)
        ]
        return await asyncio.gather(
            *(executor.execute(request, _plan(options)) for request in requests)
        )

    results = asyncio.run(run_all())

    assert {result.original_query for result in results} == {
        f"query-{index}" for index in range(20)
    }
    query_ids: set[str] = set()
    for result in results:
        assert result.graph is not None
        query_nodes = [node for node in result.graph.nodes if node.type == "query"]
        assert len(query_nodes) == 1
        assert query_nodes[0].content == result.original_query
        query_ids.add(query_nodes[0].id)
    assert len(query_ids) == 20


def test_chunk_hydration_deduplicates_chunks_and_keeps_best_event_score() -> None:
    events = FakeEvents(
        direct_rows=[
            {**EVENTS["event-direct"], "chunk_id": "chunk-shared", "score": 0.9},
            {**EVENTS["event-shared"], "chunk_id": "chunk-shared", "score": 0.8},
        ]
    )
    events.scores["event-direct"] = 0.9
    events.scores["event-shared"] = 0.8
    options = SearchOptions(
        strategy="pruned_expand_rff",
        top_k=2,
        return_type="chunk",
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
    )
    executor, _, _, _ = _executor(events=events)

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert result.events == ()
    assert len(result.chunks) == 1
    assert result.chunks[0].id == "chunk-shared"
    assert result.chunks[0].metadata["score_source"] == "rrf"
    assert result.chunks[0].metadata["vector_score"] == 0.9
    assert set(result.chunks[0].metadata["event_ids"]) == {
        "event-direct",
        "event-shared",
    }


def test_chunk_hydration_keeps_llm_rank_order_when_the_model_returns_no_scores() -> None:
    events = FakeEvents(
        direct_rows=[
            {**EVENTS["event-direct"], "chunk_id": "chunk-z", "score": 0.9},
            {**EVENTS["event-shared"], "chunk_id": "chunk-a", "score": 0.8},
        ]
    )
    options = SearchOptions(
        strategy="pruned_expand_llm",
        top_k=2,
        return_type="chunk",
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
        ranking=RankingOptions(
            method="llm",
            llm_prompt_name="select_useful_relations_local",
            on_timeout="fallback_to_score",
        ),
    )
    executor, _, _, _ = _executor(
        events=events,
        llm=FakeLLM(response={"useful_relations": [1, 0]}),
    )

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert [hit.id for hit in result.chunks] == ["chunk-a", "chunk-z"]
    assert [hit.score for hit in result.chunks] == [None, None]
    assert all(hit.metadata["score_source"] == "llm" for hit in result.chunks)
    assert [hit.metadata["vector_score"] for hit in result.chunks] == [0.8, 0.9]


def test_event_results_optionally_include_their_source_chunk() -> None:
    options = SearchOptions(
        strategy="pruned_expand_rff",
        top_k=1,
        return_type="event",
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        output=SearchOutputOptions(include_chunk=True),
    )
    executor, _, _, _ = _executor()

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert result.events[0].chunk_id == "chunk-direct"
    assert result.events[0].chunk[0].chunk_id == "chunk-direct"
    assert result.events[0].chunk[0].content == "content for chunk-direct"


def test_chunk_results_optionally_include_all_associated_events() -> None:
    events = FakeEvents(
        direct_rows=[
            {**EVENTS["event-direct"], "chunk_id": "chunk-shared", "score": 0.9},
            {**EVENTS["event-shared"], "chunk_id": "chunk-shared", "score": 0.8},
        ]
    )
    options = SearchOptions(
        strategy="pruned_expand_rff",
        top_k=1,
        return_type="chunk",
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        output=SearchOutputOptions(include_event=True),
    )
    executor, _, _, _ = _executor(events=events)

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert [ref.event_id for ref in result.chunks[0].event] == [
        "event-direct",
        "event-shared",
    ]


def _chunk_deficit_setup() -> tuple[FakeEvents, SearchOptions]:
    events = FakeEvents(
        direct_rows=[
            {**EVENTS["event-direct"], "chunk_id": "chunk-shared", "score": 0.9},
            {**EVENTS["event-shared"], "chunk_id": "chunk-shared", "score": 0.8},
            {**EVENTS["event-expanded"], "chunk_id": "chunk-expanded", "score": 0.7},
        ]
    )
    events.scores["event-expanded"] = 0.7
    options = SearchOptions(
        strategy="pruned_expand_rff",
        top_k=2,
        return_type="chunk",
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False),
    )
    return events, options


def test_chunk_deficit_tops_up_with_query_chunk_recall_in_normal_mode() -> None:
    events, options = _chunk_deficit_setup()
    chunks = FakeChunks(
        similar_rows=[
            {
                "chunk_id": "chunk-shared",
                "source_id": "source",
                "data_source_id": "ds",
                "content": "already returned",
                "score": 0.95,
            },
            {
                "chunk_id": "chunk-vector",
                "source_id": "source",
                "data_source_id": "ds",
                "heading": "Vector",
                "content": "vector recalled chunk",
                "score": 0.6,
            },
        ]
    )
    executor, _, _, _ = _executor(events=events, chunks=chunks)

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert [hit.id for hit in result.chunks] == ["chunk-shared", "chunk-vector"]
    assert result.chunks[1].metadata["recall_channel"] == "query_chunk_fallback"
    assert "score_source" not in result.chunks[1].metadata
    assert "vector_score" not in result.chunks[1].metadata


def test_chunk_deficit_appends_remaining_events_in_lite_mode() -> None:
    events, options = _chunk_deficit_setup()
    executor, _, _, _ = _executor(
        events=events,
        chunks=FakeChunks(storage_mode="lite"),
    )

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert [hit.id for hit in result.chunks] == ["chunk-shared", "chunk-expanded"]
    assert [hit.metadata["vector_score"] for hit in result.chunks] == [0.9, 0.7]
    assert all(hit.metadata["score_source"] == "rrf" for hit in result.chunks)


POOL_SIZE = 500


def _pool_rows() -> list[dict[str, Any]]:
    return [
        {**EVENTS["event-direct"], "entity_ids": ["entity-seed"], "score": 0.9},
        {**EVENTS["event-shared"], "entity_ids": ["entity-seed"], "score": 0.8},
        {**EVENTS["event-route"], "entity_ids": ["entity-route"], "score": 0.7},
        {**EVENTS["event-expanded"], "entity_ids": ["entity-expanded"], "score": 0.75},
    ]


@dataclass
class PoolEvents:
    pool_rows: list[dict[str, Any]] = field(default_factory=_pool_rows)
    bm25_order: list[str] = field(
        default_factory=lambda: ["event-direct", "event-route", "event-shared", "event-expanded"]
    )
    pool_calls: int = 0
    event_id_score_calls: int = 0
    pool_build_k: list[int] = field(default_factory=list)

    async def search_similar_by_content(
        self, query_vector: list[float], **kwargs: Any
    ) -> list[dict[str, Any]]:
        del query_vector
        event_ids = kwargs.get("event_ids")
        if event_ids is None:
            self.pool_calls += 1
            self.pool_build_k.append(kwargs.get("k"))
            return list(self.pool_rows)
        self.event_id_score_calls += 1
        excluded = set(kwargs.get("exclude_event_ids") or ())
        return [
            dict(row)
            for row in self.pool_rows
            if row["event_id"] in event_ids and row["event_id"] not in excluded
        ]

    async def search_bm25_by_text(
        self, query: str, event_ids: list[str], **kwargs: Any
    ) -> list[dict[str, Any]]:
        del query, kwargs
        return [
            {"event_id": event_id, "score": 1.0}
            for event_id in self.bm25_order
            if event_id in event_ids
        ]

    async def get_events_by_ids(self, event_ids: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        by_id = {
            row["event_id"]: {key: value for key, value in row.items() if key != "score"}
            for row in self.pool_rows
        }
        return [by_id[event_id] for event_id in event_ids if event_id in by_id]


@dataclass
class FailFirstPoolEvents(PoolEvents):
    fail_calls_left: int = 1

    async def search_similar_by_content(
        self, query_vector: list[float], **kwargs: Any
    ) -> list[dict[str, Any]]:
        if kwargs.get("event_ids") is None and self.fail_calls_left > 0:
            self.fail_calls_left -= 1
            raise RuntimeError("pool build boom")
        return await super().search_similar_by_content(query_vector, **kwargs)


class PoolFakeRelations(FakeRelations):
    def __init__(self, *, expand: bool = False) -> None:
        super().__init__(expand=expand)
        self.get_relations_calls = 0

    async def get_relations_by_entity_ids_limited(
        self, entity_ids: list[str], **kwargs: Any
    ) -> list[dict[str, Any]]:
        self.get_relations_calls += 1
        return await super().get_relations_by_entity_ids_limited(entity_ids, **kwargs)


class PoolEntities:
    def __init__(self, entity_ids: list[str] | None = None) -> None:
        self.entity_ids = entity_ids or ["entity-seed"]
        self.search_similar_batch_calls = 0
        self.get_entities_by_ids_calls = 0

    async def search_similar_batch(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        self.search_similar_batch_calls += 1
        return [{"entity_id": eid, "name": eid, "score": 0.95} for eid in self.entity_ids]

    async def get_entities_by_ids(
        self, entity_ids: list[str], **kwargs: Any
    ) -> list[dict[str, Any]]:
        self.get_entities_by_ids_calls += 1
        return [{"entity_id": eid, "name": eid, "description": "hydrated"} for eid in entity_ids]


def test_pooled_serves_entity_events_from_memory() -> None:
    options = SearchOptions(strategy="pruned_expand_rff", top_k=4)
    events = PoolEvents()
    relations = PoolFakeRelations(expand=True)
    executor, _, _, _ = _executor(events=events, relations=relations)

    result = asyncio.run(executor.execute(_request(options), _plan(options, pool_size=POOL_SIZE)))

    # 池只建一次；entity→event 与 key→event 不再查向量库
    assert events.pool_calls == 1
    assert events.pool_build_k == [POOL_SIZE]
    assert events.event_id_score_calls == 0
    assert relations.get_relations_calls == 0
    assert {hit.id for hit in result.events} == {
        "event-direct",
        "event-route",
        "event-shared",
        "event-expanded",
    }
    pool_stats = result.stats["recall"]["candidate_pool"]
    assert pool_stats["requested"] == POOL_SIZE
    assert pool_stats["actual"] == 4
    assert pool_stats["saturated"] is False
    assert pool_stats["key_count"] == 3
    assert pool_stats["relation_count"] == 4
    assert pool_stats["min_score"] == 0.7


def test_pooled_call_count_is_constant_in_entity_count() -> None:
    def run(entity_ids: list[str]) -> tuple[PoolEvents, PoolFakeRelations, PoolEntities]:
        options = SearchOptions(
            strategy="pruned_expand_llm",
            top_k=3,
            ranking=RankingOptions(method="vector"),
        )
        events = PoolEvents()
        relations = PoolFakeRelations(expand=True)
        entities = PoolEntities(entity_ids=entity_ids)
        executor, _, _, _ = _executor(
            events=events,
            relations=relations,
            entities=entities,
            llm=FakeLLM(response={"named_entities": ["Acme"]}),
        )
        asyncio.run(executor.execute(_request(options), _plan(options, pool_size=POOL_SIZE)))
        return events, relations, entities

    events_1, relations_1, entities_1 = run(["entity-seed"])
    events_3, relations_3, entities_3 = run(["entity-seed", "entity-b", "entity-c"])

    # 调用次数与实体数无关：pool 构建 + 实体召回 + 2×max_hops
    assert events_1.pool_calls == events_3.pool_calls == 1
    assert events_1.event_id_score_calls == events_3.event_id_score_calls == 0
    assert relations_1.get_relations_calls == relations_3.get_relations_calls == 0
    assert entities_1.search_similar_batch_calls == entities_3.search_similar_batch_calls == 1
    assert entities_1.get_entities_by_ids_calls == entities_3.get_entities_by_ids_calls == 1
    assert len(relations_1.score_calls) == len(relations_3.score_calls) == 1


def test_pool_degradation_falls_back_to_vector_source() -> None:
    options = SearchOptions(strategy="pruned_expand_rff", top_k=3)
    events = FailFirstPoolEvents()
    executor, _, _, _ = _executor(events=events, relations=FakeRelations(expand=True))

    result = asyncio.run(executor.execute(_request(options), _plan(options, pool_size=POOL_SIZE)))

    # 建池失败不导致搜索失败，降级回向量直查
    assert result.events
    assert "event-direct" in {hit.id for hit in result.events}


def test_rank_events_backfills_missing_vector_scores_from_pool() -> None:
    from aimlab.sag.modules.search.base import _SearchExecutionState
    from aimlab.sag.modules.search.pool import PooledCandidateSource

    options = SearchOptions(
        strategy="pruned_expand_rff",
        top_k=2,
        ranking=RankingOptions(method="vector"),
    )
    events = PoolEvents()
    executor, _, _, _ = _executor(events=events)
    plan = _plan(options, pool_size=POOL_SIZE)
    pool = PooledCandidateSource(
        repositories=SimpleNamespace(
            entities=FakeEntities(),
            events=events,
            event_entities=PoolFakeRelations(),
            source_chunks=FakeChunks(),
        ),
        query_embedding=[1.0, 0.0],
        data_source_ids=["ds"],
        pool_size=POOL_SIZE,
    )
    asyncio.run(pool._ensure_built())
    state = _SearchExecutionState()
    state.candidates = pool
    state.recall_channels["event_vector"] = ["event-direct", "event-shared"]
    state.event_score_components["event-direct"] = {"vector": 0.9}

    _, scores, _ = asyncio.run(executor._rank_events(_request(options), plan, state))

    # event-shared 无 vector 分量，缺分回退到池分（0.8）；event-direct 保持原分
    assert scores["event-direct"] == 0.9
    assert scores["event-shared"] == 0.8
    assert state.event_score_components["event-shared"]["vector"] == 0.8


def test_production_llm_rank_bounds_candidate_content() -> None:
    class PromptCapturingLLM(FakeLLM):
        def __init__(self) -> None:
            super().__init__({"results": [{"index": 0, "score": 0.9}]})
            self.messages: list[Any] = []

        async def chat_with_schema(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            self.messages = list(args[0])
            return await super().chat_with_schema(*args, **kwargs)

    from aimlab.sag.modules.search.base import _SearchExecutionState

    llm = PromptCapturingLLM()
    executor, _, _, _ = _executor(llm=llm)
    plan = _plan(
        SearchOptions(
            strategy="pruned_expand_llm",
            top_k=1,
            ranking=RankingOptions(
                method="llm",
                llm_prompt_name="llm_rank_events",
                llm_max_content_chars=8,
            ),
        )
    )

    ranked, scores = asyncio.run(
        executor._llm_rank(
            "q",
            ["event-0"],
            {"event-0": {"event_id": "event-0", "title": "Title", "content": "abcdefgh-tail"}},
            plan,
            _SearchExecutionState(),
        )
    )

    rendered = "\n".join(str(message.content) for message in llm.messages)
    assert ranked == ["event-0"]
    assert scores == {"event-0": 0.9}
    assert "abcdefgh" in rendered
    assert "-tail" not in rendered


def test_chunk_return_type_returns_chunk_anchored_graph() -> None:
    events, _ = _chunk_deficit_setup()
    options = SearchOptions(
        strategy="pruned_expand_rff",
        top_k=2,
        return_type="chunk",
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False),
        output=SearchOutputOptions(return_graph=True, return_paths=True),
    )
    executor, _, _, _ = _executor(events=events)

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert result.events == ()
    assert len(result.chunks) == 1
    assert result.chunks[0].id == "chunk-shared"
    assert result.graph is not None
    assert {node.id for node in result.graph.nodes if node.type == "chunk"} == {"chunk-shared"}
    chunk_clues = [clue for clue in result.graph.clues if clue.to_id == "chunk-shared"]
    assert chunk_clues
    assert all(clue.method == "chunk_link" for clue in chunk_clues)
    assert result.paths is not None
    assert set(result.paths.shortest_paths) == {"chunk-shared"}


def test_chunk_fallback_connects_to_query_node_in_graph() -> None:
    events, _ = _chunk_deficit_setup()
    chunks = FakeChunks(
        similar_rows=[
            {
                "chunk_id": "chunk-vector",
                "source_id": "source",
                "data_source_id": "ds",
                "heading": "Vector",
                "content": "vector recalled chunk",
                "score": 0.6,
            }
        ]
    )
    options = SearchOptions(
        strategy="pruned_expand_rff",
        top_k=2,
        return_type="chunk",
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False),
        output=SearchOutputOptions(return_graph=True, return_paths=True),
    )
    executor, _, _, _ = _executor(events=events, chunks=chunks)

    result = asyncio.run(executor.execute(_request(options), _plan(options)))

    assert [hit.id for hit in result.chunks] == ["chunk-shared", "chunk-vector"]
    assert result.chunks[1].metadata["recall_channel"] == "query_chunk_fallback"
    assert result.graph is not None
    fallback_clues = [clue for clue in result.graph.clues if clue.to_id == "chunk-vector"]
    assert len(fallback_clues) == 1
    assert fallback_clues[0].method == "query_chunk_fallback"
    from_node = next(node for node in result.graph.nodes if node.id == fallback_clues[0].from_id)
    assert from_node.type == "query"
    assert result.paths is not None
    assert set(result.paths.shortest_paths) == {"chunk-shared", "chunk-vector"}


class CapturingLLM(FakeLLM):
    """FakeLLM that records the structured_output_mode of every chat_with_schema call."""

    def __init__(self, response: dict[str, Any] | None = None) -> None:
        super().__init__(response)
        self.structured_modes: list[str | None] = []

    async def chat_with_schema(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.structured_modes.append(kwargs.get("structured_output_mode"))
        return await super().chat_with_schema(*args, **kwargs)


def test_ner_call_forwards_search_structured_output_mode() -> None:
    # 独立 NER（生产路径 production.py 的实体抽取调用）应透传请求级 structured_output_mode
    options = SearchOptions(
        strategy="pruned_expand_llm",
        query=QueryProcessingOptions(
            rewrite=False,
            entity_extraction="llm",
            max_rewrites=0,
        ),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
        ranking=RankingOptions(method="vector"),
        structured_output_mode="prompt_only",
    )
    llm = CapturingLLM(response={"named_entities": ["Acme"]})
    executor, _, _, _ = _executor(llm=llm)

    asyncio.run(executor.execute(_request(options), _plan(options)))

    assert llm.structured_modes == ["prompt_only"]


def test_llm_rank_call_forwards_search_structured_output_mode() -> None:
    # LLM 精排（production.py 的 LLM ranking 调用）同样透传请求级结构化输出模式
    options = SearchOptions(
        strategy="pruned_expand_llm",
        top_k=2,
        recall=RecallOptions(entity=EntityRecallOptions(enabled=False)),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
        ranking=RankingOptions(
            method="llm",
            llm_prompt_name="llm_rank_events",
            on_timeout="fallback_to_score",
        ),
        structured_output_mode="json_object",
    )
    llm = CapturingLLM(
        response={
            "results": [
                {"index": 1, "score": 0.95},
                {"index": 0, "score": 0.8},
            ]
        }
    )
    executor, _, _, _ = _executor(llm=llm)

    asyncio.run(executor.execute(_request(options), _plan(options)))

    assert llm.structured_modes, "搜索流程应触发至少一次 chat_with_schema"
    assert set(llm.structured_modes) == {"json_object"}


def test_llm_rewrite_call_forwards_search_structured_output_mode() -> None:
    # 查询改写调用应透传请求级结构化输出模式（rewrite=True 时触发）
    options = SearchOptions(
        strategy="pruned_expand_llm",
        query=QueryProcessingOptions(
            rewrite=True,
            entity_extraction="disabled",
            max_rewrites=1,
        ),
        graph=GraphSearchOptions(enabled=False, max_hops=0),
        ranking=RankingOptions(method="vector"),
        structured_output_mode="prompt_only",
    )
    llm = CapturingLLM(
        response={
            "rewritten_query": "Acme funding",
            "entities": ["Acme"],
            "named_entities": ["Acme"],
        }
    )
    executor, _, _, _ = _executor(llm=llm)

    asyncio.run(executor.execute(_request(options), _plan(options)))

    assert llm.structured_modes, "搜索流程应触发至少一次 chat_with_schema"
    assert set(llm.structured_modes) == {"prompt_only"}
