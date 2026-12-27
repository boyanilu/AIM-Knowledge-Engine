from __future__ import annotations

import asyncio
from collections.abc import Sequence

import pytest

from aimlab.sag.exceptions import SagError
from aimlab.sag.guard import (
    GuardCapability,
    GuardLevel,
    GuardPolicy,
    GuardText,
    GuardVerdict,
)
from aimlab.sag.guard.adapter import GuardedSearchAdapter, _graph_nodes, _prune_graph
from aimlab.sag.pipeline import (
    GraphClue,
    GraphNode,
    PathAnalysisResult,
    SearchGraph,
    SearchHit,
    SearchOptions,
    SearchRequest,
    SearchResult,
    SearchScope,
)


def test_malformed_graph_mapping_uses_existing_degrade_path() -> None:
    graph = {"nodes": "not-a-node-list"}

    assert _graph_nodes(graph) == ((), True)
    assert _prune_graph(graph, {"event-1"}, was_mapping=True) == (graph, {"event-1"})


def test_graph_validation_does_not_swallow_other_sag_errors(monkeypatch) -> None:
    failure = SagError("system failure")

    def fail_validation(*args, **kwargs):
        raise failure

    monkeypatch.setattr(SearchGraph, "model_validate", fail_validation)

    with pytest.raises(SagError) as caught:
        _graph_nodes({"nodes": []})
    assert caught.value is failure


def _request(*, enabled: bool = True) -> SearchRequest:
    return SearchRequest(
        query="question",
        scope=SearchScope(data_source_ids=("ds",)),
        options=SearchOptions(strategy="vector", guard=enabled),
    )


class FakeAdapter:
    def __init__(self, result: SearchResult) -> None:
        self.result = result
        self.calls = 0

    async def search(self, request: SearchRequest) -> SearchResult:
        self.calls += 1
        return self.result


class KeywordGuard:
    name = "keyword"
    capabilities = frozenset({GuardCapability.BATCH})

    def __init__(self, word: str = "blocked") -> None:
        self.word = word
        self.calls: list[tuple[GuardText, ...]] = []

    async def warmup(self) -> None:
        return None

    async def inspect(self, texts: Sequence[GuardText]) -> Sequence[GuardVerdict]:
        batch = tuple(texts)
        self.calls.append(batch)
        return tuple(
            GuardVerdict(
                level=GuardLevel.BLOCK if self.word in (item.text or "") else GuardLevel.PASS
            )
            for item in batch
        )


async def test_query_block_skips_inner_search() -> None:
    request = _request().model_copy(update={"query": "blocked question"})
    inner = FakeAdapter(SearchResult(query="unused", original_query="unused"))
    adapter = GuardedSearchAdapter(inner, KeywordGuard(), GuardPolicy())

    result = await adapter.search(request)

    assert inner.calls == 0
    assert result.events == result.chunks == ()
    assert result.stats["guard"] == {
        "query_blocked": True,
        "events": 0,
        "chunks": 0,
        "errors": 0,
    }


async def test_result_filter_prunes_hits_graph_and_path_fields() -> None:
    clue_e1 = GraphClue(
        id="clue-e1",
        stage="recall",
        method="unit",
        from_id="query-node",
        to_id="event-node-1",
    )
    clue_e2 = GraphClue(
        id="clue-e2",
        stage="recall",
        method="unit",
        from_id="query-node",
        to_id="event-node-2",
    )
    clue_c2 = GraphClue(
        id="clue-c2",
        stage="recall",
        method="unit",
        from_id="query-node",
        to_id="chunk-node-2",
    )
    graph = SearchGraph(
        nodes=(
            GraphNode(id="query-node", type="query"),
            GraphNode(id="event-node-1", type="event", event_id="event-1"),
            GraphNode(
                id="event-node-2",
                type="event",
                event_id="event-2",
                description="blocked graph description",
            ),
            GraphNode(id="chunk-node-2", type="chunk", chunk_id="chunk-2"),
        ),
        clues=(clue_e1, clue_e2, clue_c2),
    )
    original = SearchResult(
        query="question",
        original_query="question",
        events=(
            SearchHit(id="event-1", title="blocked event"),
            SearchHit(id="event-2", title="clean event"),
        ),
        chunks=(
            SearchHit(id="chunk-1", content="blocked chunk"),
            SearchHit(id="chunk-2", content="clean chunk"),
        ),
        graph=graph,
        paths=PathAnalysisResult(
            shortest_paths={"event-1": (clue_e1,), "event-2": (clue_e2,)},
            longest_paths={"event-1": (clue_e1,), "event-2": (clue_e2,)},
            nodes_by_depth={
                "event-1": (GraphNode(id="entity-1", type="entity", event_id="event-1"),),
                "event-2": (GraphNode(id="entity-2", type="entity", event_id="event-2"),),
            },
        ),
        stats={"search": {"calls": 1}},
    )
    adapter = GuardedSearchAdapter(FakeAdapter(original), KeywordGuard(), GuardPolicy())

    result = await adapter.search(_request())

    assert result.events == ()
    assert [item.id for item in result.chunks] == ["chunk-2"]
    assert isinstance(result.graph, SearchGraph)
    assert [node.id for node in result.graph.nodes] == ["query-node", "chunk-node-2"]
    assert [clue.id for clue in result.graph.clues] == ["clue-c2"]
    assert result.paths is not None
    assert result.paths.shortest_paths == result.paths.longest_paths == {}
    assert result.paths.nodes_by_depth == {}
    assert result.stats["search"] == {"calls": 1}
    assert result.stats["guard"] == {
        "query_blocked": False,
        "events": 2,
        "chunks": 1,
        "errors": 0,
    }


async def test_non_event_graph_nodes_are_inspected_and_pruned() -> None:
    original = SearchResult(
        query="question",
        original_query="question",
        events=(SearchHit(id="event-1", content="clean"),),
        graph=SearchGraph(
            nodes=(
                GraphNode(id="chunk-9", type="chunk", chunk_id="chunk-9", content="blocked chunk"),
                GraphNode(id="entity-9", type="entity", name="blocked entity"),
                GraphNode(id="chunk-8", type="chunk", chunk_id="chunk-8", content="clean chunk"),
            )
        ),
    )
    adapter = GuardedSearchAdapter(FakeAdapter(original), KeywordGuard(), GuardPolicy())

    result = await adapter.search(_request())

    assert isinstance(result.graph, SearchGraph)
    assert [node.id for node in result.graph.nodes] == ["chunk-8"]
    assert result.stats["guard"]["errors"] == 0


async def test_blocked_graph_chunk_node_removes_matching_chunk_hit() -> None:
    original = SearchResult(
        query="question",
        original_query="question",
        chunks=(
            SearchHit(id="chunk-9", content="clean summary"),
            SearchHit(id="chunk-8", content="clean chunk"),
        ),
        graph=SearchGraph(
            nodes=(
                GraphNode(id="node-9", type="chunk", chunk_id="chunk-9", content="blocked chunk"),
            )
        ),
    )
    adapter = GuardedSearchAdapter(FakeAdapter(original), KeywordGuard(), GuardPolicy())

    result = await adapter.search(_request())

    assert [item.id for item in result.chunks] == ["chunk-8"]
    assert result.stats["guard"]["chunks"] == 1


async def test_candidate_paths_are_pruned_for_blocked_events() -> None:
    clue = GraphClue(
        id="clue-e1",
        stage="recall",
        method="unit",
        from_id="event-1",
        to_id="chunk-1",
    )
    original = SearchResult(
        query="question",
        original_query="question",
        events=(SearchHit(id="event-1", title="blocked event"),),
        paths=PathAnalysisResult(
            shortest_paths={"event-1": (clue,)},
            candidate_paths={"event-1": ((clue,),)},
        ),
    )
    adapter = GuardedSearchAdapter(FakeAdapter(original), KeywordGuard(), GuardPolicy())

    result = await adapter.search(_request())

    assert result.events == ()
    assert result.paths is not None
    assert result.paths.shortest_paths == {}
    assert result.paths.candidate_paths == {}


async def test_no_match_returns_original_result_object() -> None:
    original = SearchResult(
        query="question",
        original_query="question",
        events=(SearchHit(id="event-1", content="clean"),),
    )
    adapter = GuardedSearchAdapter(FakeAdapter(original), KeywordGuard(), GuardPolicy())

    assert await adapter.search(_request()) is original


async def test_request_switch_bypasses_guard() -> None:
    original = SearchResult(query="question", original_query="question")
    guard = KeywordGuard()
    adapter = GuardedSearchAdapter(FakeAdapter(original), guard, GuardPolicy())

    assert await adapter.search(_request(enabled=False)) is original
    assert guard.calls == []


class ShortGuard(KeywordGuard):
    async def inspect(self, texts: Sequence[GuardText]) -> Sequence[GuardVerdict]:
        return ()


async def test_result_length_mismatch_uses_failure_policy_and_records_error() -> None:
    original = SearchResult(query="question", original_query="question")
    adapter = GuardedSearchAdapter(
        FakeAdapter(original),
        ShortGuard(),
        GuardPolicy(on_failure="fail_open"),
    )

    result = await adapter.search(_request())

    assert result.stats["guard"] == {
        "query_blocked": False,
        "events": 0,
        "chunks": 0,
        "errors": 1,
    }


class BrokenGuard(KeywordGuard):
    async def inspect(self, texts: Sequence[GuardText]) -> Sequence[GuardVerdict]:
        raise RuntimeError("provider unavailable")


async def test_provider_failure_can_fail_closed() -> None:
    inner = FakeAdapter(SearchResult(query="unused", original_query="unused"))
    adapter = GuardedSearchAdapter(
        inner,
        BrokenGuard(),
        GuardPolicy(on_failure="fail_closed"),
    )

    result = await adapter.search(_request())

    assert inner.calls == 0
    assert result.stats["guard"]["query_blocked"] is True
    assert result.stats["guard"]["errors"] == 1


class SlowGuard(KeywordGuard):
    async def inspect(self, texts: Sequence[GuardText]) -> Sequence[GuardVerdict]:
        await asyncio.sleep(0.05)
        return tuple(GuardVerdict() for _ in texts)


async def test_provider_timeout_can_fail_open_and_records_error() -> None:
    original = SearchResult(query="question", original_query="question")
    inner = FakeAdapter(original)
    adapter = GuardedSearchAdapter(
        inner,
        SlowGuard(),
        GuardPolicy(on_failure="fail_open", timeout_seconds=0.001),
    )

    result = await adapter.search(_request())

    assert inner.calls == 1
    assert result.stats["guard"]["errors"] == 1
