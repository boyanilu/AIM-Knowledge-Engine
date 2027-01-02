from __future__ import annotations

import asyncio
from typing import Any

import pytest

from aimlab.sag.modules.search.graph import GraphCollector, GraphOutput
from aimlab.sag.modules.search.tracker import Tracker


class _FakeEntities:
    def __init__(self) -> None:
        self.requests: list[tuple[list[str], list[str]]] = []

    async def get_entities_by_ids(
        self, entity_ids: list[str], **kwargs: Any
    ) -> list[dict[str, Any]]:
        self.requests.append((list(entity_ids), list(kwargs.get("data_source_ids") or ())))
        return [
            {"entity_id": entity_id, "name": entity_id, "description": "hydrated"}
            for entity_id in entity_ids
        ]


class _FakeEvents:
    def __init__(self) -> None:
        self.requests: list[list[str]] = []

    async def get_events_by_ids(self, event_ids: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        self.requests.append(list(event_ids))
        return [
            {"event_id": event_id, "title": event_id, "content": "hydrated"}
            for event_id in event_ids
        ]


def test_record_query_id_is_stable_across_modes() -> None:
    disabled = GraphCollector(enabled=False, entities=None, events=None)
    enabled = GraphCollector(enabled=True, entities=object(), events=object())

    assert disabled.record_query(
        "Who funded Acme?", scope_fingerprint="scope"
    ) == enabled.record_query("Who funded Acme?", scope_fingerprint="scope")


def test_disabled_collector_is_a_pure_noop() -> None:
    collector = GraphCollector(enabled=False, entities=None, events=None)
    query_id = collector.record_query("Who funded Acme?", scope_fingerprint="scope")

    assert query_id.startswith("query-")
    # 返回轻量合成 id，不建 Tracker、不落任何节点/边。
    assert (
        collector.record_event(
            row={"event_id": "event-1"},
            query_id=query_id,
            method="event_vector",
            confidence=0.9,
        )
        == ""
    )
    assert (
        collector.record_entity(
            row={"entity_id": "entity-1"},
            query_id=query_id,
            scores={"entity_bm25": 0.9},
        )
        == ""
    )
    collector.record_event_routes(
        row={"event_id": "event-2"},
        event_id="event-2",
        relations=[{"entity_id": "entity-1", "score": 0.8}],
    )
    collector.record_expansion_entity(row={"entity_id": "entity-3"}, hop=1)
    collector.record_expansion_event(row={"event_id": "event-3"}, hop=1)
    # 端点从未注册也不会抛错 → 证明没有任何边被真正记录。
    collector.record_expansion_edge(
        method="rel",
        from_id="missing-a",
        to_id="missing-b",
        confidence=0.5,
        hop=1,
    )
    assert (
        collector.record_chunk(
            row={"chunk_id": "chunk-1"},
            query_id=query_id,
            event_ids=[],
        )
        == ""
    )

    assert collector._tracker_or_none is None


def test_disabled_collector_build_returns_empty_output() -> None:
    collector = GraphCollector(enabled=False, entities=None, events=None)
    out = asyncio.run(
        collector.build(
            final_event_ids=["event-1"],
            data_source_ids=["ds"],
            return_paths=True,
            return_type="event",
            max_hops=1,
        )
    )
    assert isinstance(out, GraphOutput)
    assert out.graph is None
    assert out.path_result is None


def test_expansion_fetches_scoped_metadata_only_for_graph_output() -> None:
    entities = _FakeEntities()
    for enabled in (False, True):
        collector = GraphCollector(enabled=enabled, entities=entities, events=None)
        asyncio.run(
            collector.record_expansion_entities(["e1", "e2"], data_source_ids=["src"], hop=1)
        )
        if enabled:
            assert entities.requests == [(["e1", "e2"], ["src"])]
            assert set(collector._tracker.all_nodes) == {"e1", "e2"}
        else:
            assert not entities.requests


def test_enabled_collector_build_marks_final_edges_and_hydrates() -> None:
    entities = _FakeEntities()
    events = _FakeEvents()
    collector = GraphCollector(enabled=True, entities=entities, events=events)
    query_id = collector.record_query("Who funded Acme?", scope_fingerprint="scope")
    collector.record_event(
        row={"event_id": "event-1"},
        query_id=query_id,
        method="event_vector",
        confidence=0.9,
        source="vector_projection",
    )

    out = asyncio.run(
        collector.build(
            final_event_ids=["event-1"],
            data_source_ids=["ds"],
            return_paths=True,
            return_type="event",
            max_hops=0,
        )
    )

    assert out.graph is not None
    assert {node.id for node in out.graph.nodes} == {query_id, "event-1"}
    event_node = next(node for node in out.graph.nodes if node.type == "event")
    assert event_node.content == "hydrated"
    assert len(out.graph.clues) == 1
    assert out.graph.clues[0].visibility == "final"
    assert entities.requests == [([], ["ds"])]
    assert events.requests == [["event-1"]]
    assert out.path_result is not None
    assert len(out.path_result.shortest_paths["event-1"]) == 1


def test_enabled_collector_merges_nodes_via_tracker_priority() -> None:
    collector = GraphCollector(enabled=True, entities=object(), events=object())
    query_id = collector.record_query("Who funded Acme?", scope_fingerprint="scope")
    # entity 节点必须先于路由边注册（与 production.py 的调用顺序一致）。
    collector.record_entity(
        row={"entity_id": "entity-1"},
        query_id=query_id,
        scores={"entity_bm25": 0.8},
    )
    # 先以 stub 记录 event，再以 vector_projection 补全 → 内容被合并且不新增节点。
    collector.record_event_routes(
        row={"event_id": "event-1"},
        event_id="event-1",
        relations=[{"entity_id": "entity-1", "score": 0.8}],
    )
    collector.record_event(
        row={"event_id": "event-1", "title": "Funding"},
        query_id=query_id,
        method="event_vector",
        confidence=0.9,
        source="vector_projection",
    )
    tracker: Tracker = collector._tracker
    assert tracker is not None
    assert len(tracker.all_nodes) == 3
    assert tracker.all_nodes["event-1"].title == "Funding"
    assert tracker.all_nodes["event-1"].hop == 0


def test_chunk_mode_builds_chunk_anchored_graph_and_paths() -> None:
    entities = _FakeEntities()
    events = _FakeEvents()
    collector = GraphCollector(enabled=True, entities=entities, events=events)
    query_id = collector.record_query("Who funded Acme?", scope_fingerprint="scope")
    collector.record_event(
        row={"event_id": "event-1"},
        query_id=query_id,
        method="event_vector",
        confidence=0.9,
        source="vector_projection",
    )
    collector.record_chunk(
        row={"chunk_id": "chunk-1", "heading": "Heading", "content": "c1 body"},
        query_id=query_id,
        event_ids=["event-1"],
        confidence=0.9,
    )

    out = asyncio.run(
        collector.build(
            final_event_ids=["event-1"],
            final_chunk_ids=["chunk-1"],
            data_source_ids=["ds"],
            return_paths=True,
            return_type="chunk",
            max_hops=0,
        )
    )

    assert out.graph is not None
    assert {node.id for node in out.graph.nodes} == {query_id, "event-1", "chunk-1"}
    chunk_node = next(node for node in out.graph.nodes if node.type == "chunk")
    assert chunk_node.chunk_id == "chunk-1"
    assert chunk_node.title == "Heading"
    assert chunk_node.content == "c1 body"
    chunk_clues = [clue for clue in out.graph.clues if clue.to_id == "chunk-1"]
    assert len(chunk_clues) == 1
    assert chunk_clues[0].method == "chunk_link"
    assert chunk_clues[0].from_id == "event-1"
    assert chunk_clues[0].visibility == "final"
    assert entities.requests == [([], ["ds"])]
    assert events.requests == [["event-1"]]
    assert out.path_result is not None
    assert len(out.path_result.shortest_paths["chunk-1"]) == 2  # query→event→chunk


def test_chunk_fallback_connects_to_query() -> None:
    entities = _FakeEntities()
    events = _FakeEvents()
    collector = GraphCollector(enabled=True, entities=entities, events=events)
    query_id = collector.record_query("Who funded Acme?", scope_fingerprint="scope")
    collector.record_chunk(
        row={"chunk_id": "chunk-fb", "heading": "FB", "content": "fallback"},
        query_id=query_id,
        event_ids=[],
        confidence=0.6,
    )

    out = asyncio.run(
        collector.build(
            final_event_ids=[],
            final_chunk_ids=["chunk-fb"],
            data_source_ids=["ds"],
            return_paths=True,
            return_type="chunk",
            max_hops=0,
        )
    )

    assert out.graph is not None
    assert {node.id for node in out.graph.nodes} == {query_id, "chunk-fb"}
    clues_to_chunk = [clue for clue in out.graph.clues if clue.to_id == "chunk-fb"]
    assert len(clues_to_chunk) == 1
    assert clues_to_chunk[0].method == "query_chunk_fallback"
    assert clues_to_chunk[0].from_id == query_id
    assert clues_to_chunk[0].visibility == "final"
    assert out.path_result is not None
    assert len(out.path_result.shortest_paths["chunk-fb"]) == 1


def test_record_chunk_falls_back_to_query_when_events_not_in_graph() -> None:
    entities = _FakeEntities()
    events = _FakeEvents()
    collector = GraphCollector(enabled=True, entities=entities, events=events)
    query_id = collector.record_query("Who funded Acme?", scope_fingerprint="scope")
    collector.record_chunk(
        row={"chunk_id": "chunk-1", "content": "c1"},
        query_id=query_id,
        event_ids=["event-missing"],
    )

    out = asyncio.run(
        collector.build(
            final_event_ids=[],
            final_chunk_ids=["chunk-1"],
            data_source_ids=["ds"],
            return_paths=True,
            return_type="chunk",
            max_hops=0,
        )
    )

    # 关联事件不在图内：跳过 event→chunk，兜底连 query→chunk，chunk 不孤立。
    assert out.graph is not None
    assert {node.id for node in out.graph.nodes} == {query_id, "chunk-1"}
    clues_to_chunk = [clue for clue in out.graph.clues if clue.to_id == "chunk-1"]
    assert len(clues_to_chunk) == 1
    assert clues_to_chunk[0].method == "query_chunk_fallback"
    assert clues_to_chunk[0].from_id == query_id
    assert clues_to_chunk[0].visibility == "final"
    assert out.path_result is not None
    assert len(out.path_result.shortest_paths["chunk-1"]) == 1


def test_disabled_collector_chunk_build_returns_empty_output() -> None:
    collector = GraphCollector(enabled=False, entities=None, events=None)
    out = asyncio.run(
        collector.build(
            final_event_ids=["event-1"],
            final_chunk_ids=["chunk-1"],
            data_source_ids=["ds"],
            return_paths=True,
            return_type="chunk",
            max_hops=1,
        )
    )
    assert out.graph is None
    assert out.path_result is None


def test_chunk_build_without_final_chunk_ids_raises() -> None:
    collector = GraphCollector(enabled=True, entities=_FakeEntities(), events=_FakeEvents())
    collector.record_query("Who funded Acme?", scope_fingerprint="scope")
    # 漏传 final_chunk_ids（None，区别于空列表 []）是调用方契约违例，直接报错而非静默空图。
    from aimlab.sag.exceptions import InvalidInputError

    with pytest.raises(InvalidInputError):
        asyncio.run(
            collector.build(
                final_event_ids=["event-1"],
                data_source_ids=["ds"],
                return_paths=True,
                return_type="chunk",
                max_hops=0,
            )
        )


def test_chunk_build_without_chunks_degrades_gracefully() -> None:
    collector = GraphCollector(enabled=True, entities=_FakeEntities(), events=_FakeEvents())
    collector.record_query("Who funded Acme?", scope_fingerprint="scope")
    out = asyncio.run(
        collector.build(
            final_event_ids=[],
            final_chunk_ids=[],
            data_source_ids=["ds"],
            return_paths=True,
            return_type="chunk",
            max_hops=0,
        )
    )
    assert out.graph is not None
    assert out.graph.nodes == ()
    assert out.graph.clues == ()
    assert out.path_result is not None
    assert out.path_result.shortest_paths == {}
