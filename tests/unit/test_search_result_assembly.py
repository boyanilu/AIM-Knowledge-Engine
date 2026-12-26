"""搜索返回结构统一：vector 与 production 的同构性测试。

对照 search-result-unify.md 的规范形态，验证：
1. 两策略在同一份 fake 数据上产出同构的 stats 骨架与 chunk hit 字段语义
2. vector 的 include_event=True 真正挂上事项关联（本次改造的直接起因）
3. 对未声明 REFS 的 spec 传 include_event → 剥离选项 + warning
4. profile policy 与 spec 声明漂移时启动期交叉校验报错
5. 宿主自定义 executor 返回残缺 stats 时 orchestrator 补齐骨架
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from aimlab.sag.modules.search.assembly import ResultHydrator, SearchResultBuilder
from aimlab.sag.modules.search.catalog import builtin_executor_specs
from aimlab.sag.modules.search.orchestrator import SearchOrchestrator
from aimlab.sag.modules.search.planning import SearchPlanResolver
from aimlab.sag.modules.search.registry import (
    SearchExecutorRegistry,
    SearchExecutorSpec,
    SearchProfileRegistry,
)
from aimlab.sag.pipeline import (
    SearchHit,
    SearchOptions,
    SearchOutputOptions,
    SearchPlanError,
    SearchRequest,
    SearchResult,
    SearchScope,
)

CANONICAL_TOP_KEYS = {"recall", "ranking", "graph", "result", "timing", "prompts", "strategy"}
CANONICAL_TIMING_KEYS = {"query", "recall", "graph", "ranking", "hydrate", "total"}


@pytest.mark.parametrize("enabled", [False, True])
async def test_ranked_candidates_are_bounded_and_do_not_change_results(enabled: bool) -> None:
    from unittest.mock import AsyncMock

    options = SearchOptions(
        strategy="pruned_expand_rff",
        top_k=1,
        output=SearchOutputOptions(include_ranked_candidates=enabled),
    )
    ids = [f"event-{index}" for index in range(25)]
    events = AsyncMock()
    events.get_events_by_ids.return_value = [
        {"event_id": event_id, "chunk_id": f"chunk-{index}", "title": event_id}
        for index, event_id in enumerate(ids[:20])
    ]
    chunks = AsyncMock()
    chunks.get_chunks_by_ids.return_value = [
        {"chunk_id": f"chunk-{index}", "heading": f"Heading {index}"} for index in range(20)
    ]
    builder = SearchResultBuilder(
        SearchRequest(query="q", scope=SearchScope(data_source_ids=("ds",)), options=options),
        SearchPlanResolver(SearchProfileRegistry.with_builtins()).resolve(options),
        hydrator=ResultHydrator(SimpleNamespace(events=events, source_chunks=chunks)),
    )
    builder.record_channel("event_vector", ids)
    builder.record_channel("entity_event", [ids[0]])
    await builder.record_ranked_events(ids, {})
    final = (SearchHit(id=ids[0]),)
    result = await builder.build(events=final)
    assert result.events == final
    assert result.stats["recall"]["event_vector"] == {"candidate_count": 25}
    if not enabled:
        assert "ranked_candidates" not in result.stats
        events.get_events_by_ids.assert_not_awaited()
        chunks.get_chunks_by_ids.assert_not_awaited()
        return
    sample = result.stats["ranked_candidates"]
    assert [item["id"] for item in sample] == ids[:20]
    assert sample[0]["score"] is None
    assert sample[0]["chunk_id"] == "chunk-0"
    assert sample[0]["heading"] == "Heading 0"
    assert sample[0]["recall_channels"] == ["event_vector", "entity_event"]
    assert sample[-1]["rank"] == 20
    assert events.get_events_by_ids.call_args.args[0] == ids[:20]


async def test_vector_ranked_candidates_are_opt_in() -> None:
    off = await _vector_result(SearchOptions(strategy="vector", return_type="chunk"))
    on = await _vector_result(
        SearchOptions(
            strategy="vector",
            return_type="chunk",
            output=SearchOutputOptions(include_ranked_candidates=True),
        )
    )
    assert on.chunks == off.chunks
    assert "ranked_candidates" not in off.stats
    assert on.stats["ranked_candidates"][0]["chunk_id"] == "chunk-1"


class AssemblyEvents:
    async def get_events_by_ids(self, event_ids: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        return [
            {
                "event_id": "event-1",
                "data_source_id": "ds",
                "source_id": "source",
                "chunk_id": "chunk-1",
                "title": "Event one",
                "content": "content of event one",
            }
        ]

    async def get_events_by_chunk_ids(
        self,
        chunk_ids: list[str],
        source_includes: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        del source_includes
        return (
            [
                {
                    "event_id": "event-1",
                    "chunk_id": "chunk-1",
                    "title": "Event one",
                    "summary": "summary one",
                    "content": "content of event one",
                }
            ]
            if "chunk-1" in chunk_ids
            else []
        )


class AssemblyChunks:
    storage_mode = "normal"

    async def get_chunks_by_ids(self, chunk_ids: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        return [
            {
                "chunk_id": chunk_id,
                "source_id": "source",
                "data_source_id": "ds",
                "heading": f"heading {chunk_id}",
                "content": f"content {chunk_id}",
            }
            for chunk_id in chunk_ids
        ]


class AssemblyVectorCore:
    async def search_chunks(self, *, query, data_source_ids, config):
        del query, data_source_ids, config
        return {
            "sections": [
                {
                    "chunk_id": "chunk-1",
                    "source_id": "source",
                    "data_source_id": "ds",
                    "heading": "heading chunk-1",
                    "content": "content chunk-1",
                    "rank": 1,
                    "score": 0.91,
                }
            ],
            "_timings": {"vector_gen": 0.02, "es_search": 0.05, "total": 0.07},
        }


class AssemblySearcherShell:
    def __init__(self) -> None:
        self._vector_searcher = AssemblyVectorCore()
        self.repositories = SimpleNamespace(
            events=AssemblyEvents(),
            source_chunks=AssemblyChunks(),
        )


def _orchestrator() -> tuple[SearchOrchestrator, AssemblySearcherShell]:
    searcher = AssemblySearcherShell()
    specs = builtin_executor_specs(
        session_factory=object(),
        repositories=searcher.repositories,
        vector_searcher=searcher._vector_searcher,
        embedding=object(),
    )
    return (
        SearchOrchestrator(
            profiles=SearchProfileRegistry.with_builtins(),
            executors=SearchExecutorRegistry(specs),
        ),
        searcher,
    )


def _production_hydrator() -> ResultHydrator:
    return ResultHydrator(AssemblySearcherShell().repositories)


async def _vector_result(options: SearchOptions) -> SearchResult:
    orchestrator, _ = _orchestrator()
    return await orchestrator.search(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",)),
            options=options,
        )
    )


async def test_vector_and_production_share_canonical_skeleton() -> None:
    vector_result = await _vector_result(SearchOptions(strategy="vector", return_type="chunk"))

    plan = SearchPlanResolver(SearchProfileRegistry.with_builtins()).resolve(
        SearchOptions(strategy="pruned_expand_rff", return_type="chunk")
    )
    builder = SearchResultBuilder(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",)),
            options=SearchOptions(strategy="pruned_expand_rff", return_type="chunk"),
        ),
        plan,
        hydrator=_production_hydrator(),
    )
    builder.record_channel("event_vector", ["event-1"])
    builder.set_ranking(method="vector", fallback_reason=None)
    production_result = await builder.build()

    for result in (vector_result, production_result):
        assert CANONICAL_TOP_KEYS - {"strategy"} <= set(result.stats)
        assert set(result.stats["timing"]) == CANONICAL_TIMING_KEYS
        assert set(result.stats["graph"]) == {"enabled", "node_count", "clue_count"}
        assert set(result.stats["result"]) == {"event_count", "chunk_count"}
        assert set(result.stats["ranking"]) >= {"method", "fallback_reason"}
        assert result.graph is None
    assert vector_result.stats["strategy"]["executor"] == "vector"


async def test_vector_hits_carry_recall_channel_metadata() -> None:
    result = await _vector_result(SearchOptions(strategy="vector", return_type="chunk"))
    hit = result.chunks[0]
    assert hit.id == "chunk-1"
    assert hit.metadata == {"recall_channel": "chunk_vector"}
    assert result.stats["recall"]["chunk_vector"] == {"candidate_count": 1}


def test_image_chunk_hit_preserves_type_and_section_references() -> None:
    hit = ResultHydrator.chunks_from_rows(
        [
            {
                "chunk_id": "image-chunk-1",
                "source_id": "source",
                "data_source_id": "ds",
                "heading": "roadmap",
                "content": "Beta 版本将于 3 月发布",
                "chunk_type": "IMAGE",
                "references": ["image-section-1"],
                "score": 0.95,
            }
        ],
        recall_channel="chunk_vector",
    )[0]

    assert hit.metadata == {
        "recall_channel": "chunk_vector",
        "chunk_type": "IMAGE",
        "references": ["image-section-1"],
    }


def test_table_chunk_hit_preserves_record_group_provenance() -> None:
    hit = ResultHydrator.chunks_from_rows(
        [
            {
                "chunk_id": "chunk-table-1",
                "content": "umbrella-60 total 63.14275",
                "extra_data": {
                    "record_group_id": "rg-windproof-60",
                    "table_index": 2,
                    "cell_range": {
                        "row_start": 7,
                        "row_end": 11,
                        "column_start": 2,
                        "column_end": 6,
                    },
                    "sheet_name": "双层成本",
                },
            }
        ],
        recall_channel="chunk_vector",
    )[0]

    assert hit.metadata == {
        "recall_channel": "chunk_vector",
        "record_group_id": "rg-windproof-60",
        "table_index": 2,
        "cell_range": {
            "row_start": 7,
            "row_end": 11,
            "column_start": 2,
            "column_end": 6,
        },
        "sheet_name": "双层成本",
    }


async def test_vector_timings_tolerate_none_and_missing() -> None:
    """宿主 searcher 返回 "_timings": None 或缺 key 时不崩，计时补 0.0。"""

    class NoneTimingsCore:
        async def search_chunks(self, *, query, data_source_ids, config):
            del query, data_source_ids, config
            return {
                "sections": [
                    {
                        "chunk_id": "chunk-1",
                        "source_id": "s",
                        "data_source_id": "ds",
                        "heading": "h",
                        "content": "c",
                        "score": 0.9,
                    }
                ],
                "_timings": None,
            }

    searcher = AssemblySearcherShell()
    searcher._vector_searcher = NoneTimingsCore()
    specs = builtin_executor_specs(
        session_factory=object(),
        repositories=searcher.repositories,
        vector_searcher=searcher._vector_searcher,
        embedding=object(),
    )
    orchestrator = SearchOrchestrator(
        profiles=SearchProfileRegistry.with_builtins(),
        executors=SearchExecutorRegistry(specs),
    )
    result = await orchestrator.search(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",)),
            options=SearchOptions(strategy="vector", return_type="chunk"),
        )
    )
    assert result.stats["timing"]["query"] == 0.0
    assert result.stats["timing"]["recall"] == 0.0


async def test_vector_include_event_attaches_event_refs() -> None:
    result = await _vector_result(
        SearchOptions(
            strategy="vector",
            return_type="chunk",
            output=SearchOutputOptions(include_event=True),
        )
    )
    hit = result.chunks[0]
    assert hit.event
    assert hit.event[0].event_id == "event-1"
    assert hit.event[0].title == "Event one"


async def test_unsupported_refs_option_is_ignored_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """未声明 REFS 的 spec：传 include_event 不报错，剥离选项 + warning，hit.event 保持空。"""

    seen_plans: list[Any] = []

    class NoRefsExecutor:
        async def execute(self, request, plan):  # noqa: ANN001
            seen_plans.append(plan)
            return SearchResult(
                query=request.query,
                original_query=request.query,
                chunks=(SearchHit(id="chunk-1", content="c"),),
            )

    profiles = SearchProfileRegistry.with_builtins()
    profiles.register(
        profiles.get("vector").model_copy(update={"name": "no_refs", "executor": "no_refs"})
    )
    executors = SearchExecutorRegistry()
    executors.register(
        SearchExecutorSpec(
            name="no_refs",
            executor=NoRefsExecutor(),
            supported_return_types=frozenset({"chunk"}),
            supported_ranking_methods=frozenset({"vector"}),
            supports_graph_output=False,
            supports_refs=False,
        )
    )
    orchestrator = SearchOrchestrator(profiles=profiles, executors=executors)
    with caplog.at_level("WARNING", logger="aimlab.sag.search.registry"):
        result = await orchestrator.search(
            SearchRequest(
                query="q",
                scope=SearchScope(data_source_ids=("ds",)),
                options=SearchOptions(
                    strategy="no_refs",
                    return_type="chunk",
                    output=SearchOutputOptions(include_event=True),
                ),
            )
        )
    assert any("include_event" in record.message for record in caplog.records)
    assert seen_plans[0].output.include_event is False
    assert result.chunks and result.chunks[0].event == ()


def test_profile_policy_drift_fails_at_composition_time() -> None:
    profiles = SearchProfileRegistry.with_builtins()
    drifting = profiles.get("vector").model_copy(
        update={
            "policy": profiles.get("vector").policy.model_copy(update={"allow_graph_output": True})
        }
    )
    profiles.register(drifting, replace=True)

    executors = SearchExecutorRegistry()
    for name in {str(profile.executor) for profile in profiles.values()}:
        is_vector = name == "vector"
        executors.register(
            SearchExecutorSpec(
                name=name,
                executor=_NoopExecutor(),
                # vector spec 不声明 graph 输出，而漂移后的 vector policy 允许
                supports_graph_output=not is_vector,
                supports_paths=not is_vector,
            )
        )
    with pytest.raises(SearchPlanError) as raised:
        executors.validate_profiles(profiles)
    assert raised.value.code == "search_profile_executor_capability_drift"


class _NoopExecutor:
    async def execute(self, request, plan):  # noqa: ANN001
        del plan
        return SearchResult(query=request.query, original_query=request.query)


async def test_orchestrator_backfills_missing_stats_skeleton() -> None:
    class PartialExecutor:
        async def execute(self, request, plan):  # noqa: ANN001
            del plan
            return SearchResult(
                query=request.query,
                original_query=request.query,
                chunks=(SearchHit(id="chunk-1", content="c"),),
                stats={
                    "backend": "host-custom",
                    "timing": {"host_stage": 0.42, "total": 0.9},
                },
            )

    profiles = SearchProfileRegistry.with_builtins()
    profiles.register(
        profiles.get("vector").model_copy(update={"name": "host_custom", "executor": "host_custom"})
    )
    executors = SearchExecutorRegistry()
    executors.register(
        SearchExecutorSpec(
            name="host_custom",
            executor=PartialExecutor(),
            supported_return_types=frozenset({"chunk"}),
            supported_ranking_methods=frozenset({"vector"}),
        )
    )
    orchestrator = SearchOrchestrator(profiles=profiles, executors=executors)

    result = await orchestrator.search(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",)),
            options=SearchOptions(strategy="host_custom", return_type="chunk"),
        )
    )

    stats = result.stats
    assert stats["backend"] == "host-custom"  # 宿主自定义 key 不丢
    assert CANONICAL_TOP_KEYS <= set(stats)
    assert stats["timing"]["host_stage"] == 0.42  # 宿主自定义 timing key 不丢
    assert stats["timing"]["total"] == 0.9  # 宿主已有 canonical key 不被覆盖
    assert CANONICAL_TIMING_KEYS <= set(stats["timing"])  # 缺的阶段补 0.0
    assert stats["timing"]["recall"] == 0.0
    assert stats["graph"] == {"enabled": False, "node_count": 0, "clue_count": 0}
    assert stats["result"] == {"event_count": 0, "chunk_count": 0}
    assert stats["recall"] == {}
    assert stats["prompts"] == {}
