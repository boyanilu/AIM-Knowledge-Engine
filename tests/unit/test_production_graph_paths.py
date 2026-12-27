from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from aimlab.sag.modules.search.path_analyzer import PathAnalyzer
from aimlab.sag.modules.search.tracker import Tracker
from aimlab.sag.pipeline import GraphNode, SearchGraph, StageInputError


def _add_origin(tracker: Tracker, *, scope: str = "scope") -> str:
    node = tracker.build_query_node("Who funded Acme?", scope_fingerprint=scope)
    tracker.add_node(node)
    return node.id


def _add_entity(tracker: Tracker, entity_id: str, *, hop: int = 0) -> None:
    tracker.add_node(
        tracker.build_entity_node(
            {"entity_id": entity_id, "name": entity_id},
            stage="recall",
            hop=hop,
        )
    )


def _add_event(tracker: Tracker, event_id: str) -> None:
    tracker.add_node(
        tracker.build_event_node(
            {"event_id": event_id, "title": event_id},
            stage="recall",
        )
    )


def test_tracker_ids_are_deterministic_and_business_nodes_require_ids() -> None:
    first = Tracker.build_query_node(" query ", scope_fingerprint="scope-a")
    second = Tracker.build_query_node("query", scope_fingerprint="scope-a")
    other_scope = Tracker.build_query_node("query", scope_fingerprint="scope-b")

    assert first.id == second.id
    assert first.id != other_scope.id
    with pytest.raises(StageInputError, match="entity_id"):
        Tracker.build_entity_node({"name": "Acme"})
    with pytest.raises(StageInputError, match="event_id"):
        Tracker.build_event_node({"title": "Funding"})


def test_tracker_merges_nodes_by_source_priority() -> None:
    tracker = Tracker()
    tracker.add_node(
        GraphNode(id="event-1", type="event", title="stub", metadata={"stub": True}),
        source="route_stub",
    )
    tracker.add_node(
        GraphNode(
            id="event-1",
            type="event",
            title="relation detail",
            content="full content",
            metadata={"detail": True},
        ),
        source="relation_detail",
    )
    merged = tracker.add_node(
        GraphNode(
            id="event-1",
            type="event",
            title="vector projection",
            summary="vector summary",
            metadata={"projection": True},
        ),
        source="vector_projection",
    )

    assert merged.title == "relation detail"
    assert merged.content == "full content"
    assert merged.summary == "vector summary"
    assert merged.metadata == {"stub": True, "detail": True, "projection": True}


def test_tracker_deduplicates_clues_and_merges_the_strongest_values() -> None:
    tracker = Tracker()
    query_id = _add_origin(tracker)
    _add_event(tracker, "event-1")

    first = tracker.add_edge(
        stage="recall",
        method="event_vector",
        from_id=query_id,
        to_id="event-1",
        confidence=0.4,
        metadata={"first": 1},
    )
    merged = tracker.add_edge(
        stage="recall",
        method="event_vector",
        from_id=query_id,
        to_id="event-1",
        confidence=0.9,
        visibility="final",
        description="selected",
        metadata={"second": 2},
    )

    assert merged.id == first.id
    assert len(tracker.all_clues) == 1
    assert tracker.incoming["event-1"] == [first.id]
    assert merged.confidence == 0.9
    assert merged.visibility == "final"
    assert merged.description == "selected"
    assert merged.metadata == {"first": 1, "second": 2}

    duplicate_tracker = Tracker()
    duplicate_query_id = _add_origin(duplicate_tracker)
    _add_event(duplicate_tracker, "event-1")
    duplicate = duplicate_tracker.add_edge(
        stage="recall",
        method="event_vector",
        from_id=duplicate_query_id,
        to_id="event-1",
        confidence=0.1,
    )
    assert duplicate.id == first.id


def test_graph_clue_serialization_preserves_legacy_from_to_keys() -> None:
    tracker = Tracker()
    query_id = _add_origin(tracker)
    _add_event(tracker, "event-1")
    tracker.add_edge(
        stage="recall",
        method="event_vector",
        from_id=query_id,
        to_id="event-1",
    )
    graph = tracker.build_answer_graph(["event-1"])

    payload = graph.model_dump(mode="json")

    assert payload["clues"][0]["from"] == query_id
    assert payload["clues"][0]["to"] == "event-1"
    assert "from_id" not in payload["clues"][0]
    assert SearchGraph.model_validate(payload) == graph


def test_tracker_rejects_dangling_edges_and_conflicting_node_types() -> None:
    tracker = Tracker()
    query_id = _add_origin(tracker)
    with pytest.raises(StageInputError, match="端点不存在"):
        tracker.add_edge(
            stage="recall",
            method="event_vector",
            from_id=query_id,
            to_id="missing",
        )

    tracker.add_node(GraphNode(id="shared", type="entity"))
    with pytest.raises(StageInputError, match="类型发生冲突"):
        tracker.add_node(GraphNode(id="shared", type="event"))


def test_answer_graph_only_contains_nodes_reaching_final_events() -> None:
    tracker = Tracker()
    query_id = _add_origin(tracker)
    _add_entity(tracker, "entity-used")
    _add_entity(tracker, "entity-unused")
    _add_event(tracker, "event-final")
    _add_event(tracker, "event-unused")
    tracker.add_edge(
        stage="recall",
        method="entity_vector",
        from_id=query_id,
        to_id="entity-used",
    )
    tracker.add_edge(
        stage="recall",
        method="entity_relation",
        from_id="entity-used",
        to_id="event-final",
    )
    tracker.add_edge(
        stage="recall",
        method="entity_vector",
        from_id=query_id,
        to_id="entity-unused",
    )
    tracker.add_edge(
        stage="recall",
        method="entity_relation",
        from_id="entity-unused",
        to_id="event-unused",
    )

    graph = tracker.build_answer_graph(["event-final"])

    assert {node.id for node in graph.nodes} == {query_id, "entity-used", "event-final"}
    assert len(graph.clues) == 2
    node_ids = {node.id for node in graph.nodes}
    assert all(clue.from_id in node_ids and clue.to_id in node_ids for clue in graph.clues)


def test_snapshot_and_tracker_instances_are_isolated() -> None:
    tracker = Tracker()
    _add_origin(tracker)
    snapshot = tracker.snapshot()
    with pytest.raises(TypeError):
        snapshot.nodes["new"] = GraphNode(id="new", type="query")  # type: ignore[index]

    def build(index: int) -> tuple[str, tuple[str, ...]]:
        local = Tracker()
        query_id = _add_origin(local, scope=f"scope-{index}")
        _add_event(local, f"event-{index}")
        local.add_edge(
            stage="recall",
            method="event_vector",
            from_id=query_id,
            to_id=f"event-{index}",
        )
        return query_id, tuple(local.all_nodes)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(build, range(50)))
    assert len({query_id for query_id, _ in results}) == 50
    assert all(len(node_ids) == 2 for _, node_ids in results)


def _path_tracker() -> tuple[Tracker, str]:
    tracker = Tracker()
    query_id = _add_origin(tracker)
    _add_entity(tracker, "entity-short", hop=0)
    _add_entity(tracker, "entity-long", hop=1)
    _add_event(tracker, "event-final")
    tracker.add_edge(
        stage="recall",
        method="direct",
        from_id=query_id,
        to_id="event-final",
        confidence=0.3,
    )
    tracker.add_edge(
        stage="recall",
        method="entity",
        from_id=query_id,
        to_id="entity-short",
        confidence=0.9,
    )
    tracker.add_edge(
        stage="recall",
        method="relation",
        from_id="entity-short",
        to_id="event-final",
        confidence=0.8,
    )
    tracker.add_edge(
        stage="recall",
        method="entity",
        from_id=query_id,
        to_id="entity-long",
        confidence=0.95,
    )
    tracker.add_edge(
        stage="expand",
        method="cycle",
        from_id="event-final",
        to_id="entity-long",
        confidence=0.7,
        hop=1,
    )
    tracker.add_edge(
        stage="expand",
        method="relation",
        from_id="entity-long",
        to_id="event-final",
        confidence=0.6,
        hop=1,
    )
    return tracker, query_id


def test_path_analyzer_selects_shortest_and_longest_simple_paths() -> None:
    tracker, _ = _path_tracker()
    result = PathAnalyzer().analyze(
        trace=tracker,
        target_event_ids=["event-final"],
        max_depth=5,
        max_paths_per_event=20,
    )

    assert len(result.shortest_paths["event-final"]) == 1
    assert len(result.longest_paths["event-final"]) == 2
    assert [len(path) for path in result.candidate_paths["event-final"]] == [1, 2, 2]
    assert result.stats["cycle_edges_skipped"] == 1
    assert set(result.nodes_by_depth) == {"0", "1"}
    assert result.nodes_by_depth["0"][0].id == "entity-short"
    assert result.nodes_by_depth["1"][0].id == "entity-long"


def test_path_analyzer_applies_depth_and_path_count_limits() -> None:
    tracker = Tracker()
    query_id = _add_origin(tracker)
    _add_event(tracker, "event-final")
    for index in range(5):
        entity_id = f"entity-{index}"
        _add_entity(tracker, entity_id)
        tracker.add_edge(
            stage="recall",
            method=f"entity-{index}",
            from_id=query_id,
            to_id=entity_id,
        )
        tracker.add_edge(
            stage="recall",
            method=f"relation-{index}",
            from_id=entity_id,
            to_id="event-final",
        )

    limited = PathAnalyzer().analyze(
        trace=tracker,
        target_event_ids=["event-final"],
        max_depth=2,
        max_paths_per_event=2,
    )
    too_shallow = PathAnalyzer().analyze(
        trace=tracker,
        target_event_ids=["event-final"],
        max_depth=1,
        max_paths_per_event=20,
    )

    assert len(limited.candidate_paths["event-final"]) == 2
    assert limited.stats["truncated"] is True
    assert limited.stats["truncated_event_ids"] == ["event-final"]
    assert too_shallow.candidate_paths == {}
    assert too_shallow.stats["depth_edges_skipped"] == 5
    assert too_shallow.stats["truncated"] is True


def test_path_analysis_is_deterministic_and_ignores_unknown_targets() -> None:
    tracker, _ = _path_tracker()
    analyzer = PathAnalyzer()
    first = analyzer.analyze(
        trace=tracker,
        target_event_ids=["missing", "event-final", "event-final"],
        max_depth=100,
        max_paths_per_event=1000,
    )
    second = analyzer.analyze(
        trace=tracker.snapshot(),
        target_event_ids=["event-final"],
        max_depth=100,
        max_paths_per_event=1000,
    )

    assert first.shortest_paths == second.shortest_paths
    assert first.longest_paths == second.longest_paths
    assert first.candidate_paths == second.candidate_paths
    assert first.stats["max_depth"] == PathAnalyzer.HARD_MAX_DEPTH
    assert first.stats["max_paths_per_event"] == PathAnalyzer.HARD_MAX_PATHS_PER_EVENT
