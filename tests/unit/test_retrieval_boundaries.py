"""Offline searches through the public engine, SQLite snapshots and LanceDB."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from aimlab.sag import EngineConfig, EngineRuntime
from aimlab.sag.config import EmbeddingConfig, JevConfig, LLMConfig, RuntimeLimits
from aimlab.sag.core.adapters import AdapterRegistry, VectorRecord
from aimlab.sag.core.adapters.defaults import SqlAlchemyRelationalStore
from aimlab.sag.core.ai import jev
from aimlab.sag.db import SAGSourceManifest
from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope, SearchStageError
from aimlab.sag.queries import SearchPageRequest
from aimlab.sag.runtime import RuntimeResource

_QUERY = [1.0, 0.0] * 8
_SCOPE = SearchScope(data_source_ids=("local",))


class _ExpiringStore(SqlAlchemyRelationalStore):
    def session_factory(self):
        return async_sessionmaker(self.engine())

    def session(self):
        return self.session_factory()()


@pytest.fixture
async def search_engine(tmp_path, monkeypatch, request):
    config = EngineConfig(
        data_dir=str(tmp_path),
        storage_mode="normal",
        runtime_limits=RuntimeLimits(search_concurrency=1),
        llm=LLMConfig(model="offline", api_key="not-used"),
        jev=JevConfig(endpoint="https://offline.invalid", model="offline"),
        embedding=EmbeddingConfig(model="offline", schema_dimensions=len(_QUERY)),
    )
    adapters = AdapterRegistry()
    if getattr(request, "param", False):
        adapters.register("relational", "sqlite", _ExpiringStore)
    runtime = EngineRuntime(config, adapters=adapters)
    try:
        engine = runtime.bind("local", health_check=False)
        await engine.init_schema()
        async with engine:
            monkeypatch.setattr(
                engine.resources.embedding, "generate", AsyncMock(return_value=_QUERY)
            )
            yield engine
    finally:
        await runtime.aclose()


async def _publish(engine, table, rows):
    receipt = await engine.resources.vector.upsert(table, rows)
    assert receipt.success_count == len(rows), receipt
    await engine.resources.vector.publish((table,))


async def _publish_evidence(engine, rows):
    events, chunks = [], []
    for rank, (source, generation, vector) in enumerate(rows, 1):
        payload = {
            "source_id": source,
            "data_source_id": "local",
            "generation_id": generation,
            "chunk_id": f"c{rank}",
            "content": f"body {rank}",
            "rank": rank,
        }
        chunks.append(
            VectorRecord(f"c{rank}", payload, {"content_vector": vector, "heading_vector": vector})
        )
        events.append(
            VectorRecord(
                f"e{rank}",
                dict(payload, event_id=f"e{rank}", title=f"title {rank}", source_type="ARTICLE"),
                {"content_vector": vector, "title_vector": vector},
            )
        )
    await _publish(engine, "source_chunks", chunks)
    await _publish(engine, "event_vectors_wide", events)


async def test_large_scope_filters_before_global_top_k(search_engine, monkeypatch):
    engine = search_engine
    sources = tuple(f"doc-{i}" for i in range(1001))
    async with engine.resources.relational.session_factory().begin() as session:
        for source in sources:
            session.add(
                SAGSourceManifest(
                    data_source_id="local",
                    source_id=source,
                    source_type="ARTICLE",
                    active_generation_id=f"current-{source}",
                    status="ready",
                    operation_id=source,
                    fence_scope=source,
                    fence_token=1,
                )
            )
    await _publish_evidence(
        engine,
        [
            ("outside", None, _QUERY),
            (sources[-1], "obsolete", _QUERY),
            (sources[0], f"current-{sources[0]}", [0.6, 0.8] * 8),
            (sources[-1], f"current-{sources[-1]}", [0.8, 0.6] * 8),
        ],
    )

    async def model(messages, response_schema, **kwargs):
        if "named_entities" in response_schema["properties"]:
            return {"named_entities": []}
        return {"useful_relations": [0]}

    async def score(session, endpoint, api_key, payload, **kwargs):
        return {
            "model": "offline",
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "answers": {key: 0.95 if key == "0" else 0.1 for key in payload["questions"]},
        }

    monkeypatch.setattr(engine.resources.llm, "chat_with_schema", model)
    monkeypatch.setattr(jev, "_post_questions", score)
    for size in (999, 1000, 1001):
        # Keep the strongest eligible match last, across the old scope boundary.
        scope = SearchScope(
            data_source_ids=("local",), source_ids=(*sources[: size - 1], sources[-1])
        )
        for strategy in ("vector", "pruned_expand_rff", "full_expand", "pruned_expand_jev"):
            options = SearchOptions(strategy=strategy, return_type="chunk", top_k=1)
            result = await engine.search(
                SearchRequest(query="unrelated", scope=scope, options=options)
            )
            assert [hit.id for hit in result.chunks] == ["c4"], (strategy, size)
            assert result.stats["strategy"]["resolved"] == strategy


@pytest.mark.parametrize("search_engine", [False, True], indirect=True, ids=["builtin", "expiring"])
async def test_paged_graph_and_rrf_scores_match_each_answer(search_engine):
    engine = search_engine
    await _publish_evidence(engine, [("a", None, _QUERY), ("b", None, [-0.8, 0.6] * 8)])
    for kind in ("event", "chunk"):
        for with_paths in (False, True):
            options = SearchOptions(
                strategy="pruned_expand_rff",
                return_type=kind,
                top_k=2,
                graph={"enabled": False},
                recall={"entity": {"enabled": False}, "event": {"vector_threshold": 0.0}},
                output={"return_graph": True, "return_paths": with_paths},
            )
            request = SearchRequest(query="unrelated", scope=_SCOPE, options=options)
            first = await engine.search_page(SearchPageRequest(request=request, page_size=1))
            assert first.next_cursor
            resume = SearchPageRequest(cursor=first.next_cursor, cursor_request=request)
            second = await engine.search_page(resume)
            assert await engine.search_page(resume) == second
            assert second.next_cursor is None
            for rank, page in enumerate((first, second), 1):
                assert page.total == 2 and page.offset == rank - 1
                result = page.result
                (hit,) = result.events or result.chunks
                assert hit.id == f"{kind[0]}{rank}"
                assert hit.score == pytest.approx(1 / (60 + rank))
                assert hit.metadata["score_source"] == "rrf"
                assert hit.metadata["vector_score"] == pytest.approx(1.0 if rank == 1 else 0.1)
                assert result.stats["result"][f"{kind}_count"] == 1
                graph = result.graph
                assert {node.id for node in graph.nodes if node.type == kind} == {hit.id}
                assert {clue.to_id for clue in graph.clues if clue.visibility == "final"} == {
                    hit.id
                }
                assert result.stats["graph"]["node_count"] == len(graph.nodes)
                if not with_paths:
                    assert result.paths is None
                    continue
                paths = result.paths
                assert set(paths.candidate_paths) == set(paths.shortest_paths) == {hit.id}
                assert set(paths.longest_paths) == {hit.id}
                assert paths.stats["target_event_count"] == 1
                assert result.stats["path_analysis"] == paths.stats
                for path in paths.candidate_paths[hit.id]:
                    assert path[-1].to_id == hit.id
                    assert all(clue in graph.clues for clue in path)


async def test_per_hop_budget_is_shared_after_deduplication_and_scoring(search_engine):
    engine = search_engine
    events, links = [], []
    for event, vector, entities in (
        ("seed", _QUERY, ["A", "B"]),
        ("u", [0.8, 0.6] * 8, ["A"]),
        ("v", [0.6, 0.8] * 8, ["B"]),
        ("y", [0.4, 0.9] * 8, ["B"]),
        ("x", [0.4, 0.9] * 8, ["A"]),
        ("z", [0.0, 1.0] * 8, ["A", "B"]),
    ):
        payload = {
            "event_id": event,
            "source_id": "doc",
            "data_source_id": "local",
            "source_type": "ARTICLE",
        }
        events.append(
            VectorRecord(
                event,
                dict(payload, title=event, content=event, entity_ids=entities),
                {"content_vector": vector, "title_vector": vector},
            )
        )
        for entity in entities:
            links.append(
                VectorRecord(event + entity, dict(payload, entity_id=entity), {"vector": _QUERY})
            )
    await _publish(engine, "event_vectors_wide", events)
    await _publish(engine, "event_entity_vectors", links)
    await _publish(
        engine,
        "entity_vectors",
        [
            VectorRecord(
                key, {"data_source_id": "local", "entity_id": key, "name": key}, {"vector": _QUERY}
            )
            for key in ("A", "B")
        ],
    )
    for pool in (500, 0):
        for cap, expected in ((1, ["u"]), (3, ["u", "v", "x"]), (6, ["u", "v", "x", "y", "z"])):
            options = SearchOptions(
                strategy="pruned_expand_rff",
                return_type="event",
                top_k=6,
                recall={
                    "candidate_pool_size": pool,
                    "event": {"vector_top_k": 1},
                    "entity": {"enabled": False},
                },
                graph={
                    "max_hops": 1,
                    "entities_per_hop": 2,
                    "events_per_hop": cap,
                    "event_threshold": 0.0,
                },
                ranking={"method": "vector"},
                output={"return_graph": True, "return_paths": True},
            )
            request = SearchRequest(query="question", scope=_SCOPE, options=options)
            result = await engine.search(request)
            assert [hit.id for hit in result.events] == ["seed", *expected], (pool, cap)
            assert result.stats["recall"]["graph"]["candidate_count"] == len(expected)

    # A previous answer may be necessary context for the next answer. It must
    # stay in the route without remaining a final target on the second page.
    first = await engine.search_page(SearchPageRequest(request=request, page_size=1))
    second = await engine.search_page(
        SearchPageRequest(cursor=first.next_cursor, cursor_request=request)
    )
    page = second.result
    assert set(page.paths.candidate_paths) == {"u"}
    assert [clue.to_id for clue in page.paths.shortest_paths["u"]] == ["seed", "A", "u"]
    assert {clue.to_id for clue in page.graph.clues if clue.visibility == "final"} == {"u"}
    assert {node.id for group in page.paths.nodes_by_depth.values() for node in group} == {"A"}


@pytest.mark.parametrize("strategy", ["pruned_expand_rff", "atomic"])
async def test_search_drains_failed_or_cancelled_recall_before_releasing_slot(
    search_engine, monkeypatch, strategy
):
    engine = search_engine
    request = SearchRequest(
        query="unrelated", scope=_SCOPE, options=SearchOptions(strategy=strategy)
    )
    monkeypatch.setattr(
        engine.resources.llm, "chat_with_schema", AsyncMock(return_value={"named_entities": ["A"]})
    )
    monkeypatch.setattr(
        engine.resources.embedding, "batch_generate", AsyncMock(return_value=[_QUERY])
    )
    entered, stopped, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    stopping, cleanup = asyncio.Event(), asyncio.Event()
    entity_started = asyncio.Event()

    async def lookup(name, query):
        if name == "event_vectors_wide":
            entered.set()
            try:
                await release.wait()
            finally:
                stopping.set()
                await cleanup.wait()
                stopped.set()
        elif name == "entity_vectors":
            await entered.wait()
            entity_started.set()
            if cancel:
                await release.wait()
            else:
                raise TimeoutError("local lexical timeout")
        return []

    monkeypatch.setattr(engine.resources.vector, "query", lookup)
    for cancel in (False, True):
        entered.clear()
        stopped.clear()
        stopping.clear()
        cleanup.clear()
        entity_started.clear()
        release.clear()
        task = asyncio.create_task(engine.search(request))
        try:
            await asyncio.wait_for(entity_started.wait(), 5)
            if cancel:
                task.cancel()
            await asyncio.wait_for(stopping.wait(), 5)
            assert engine.runtime_snapshot[RuntimeResource.SEARCH].active == 1
            if cancel:
                task.cancel()  # Repeated cancellation must not interrupt the pending cleanup.
            cleanup.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(SearchStageError) as error:
                    await asyncio.wait_for(task, 5)
                assert isinstance(error.value.__cause__, TimeoutError)
            assert stopped.is_set()
            assert engine.runtime_snapshot[RuntimeResource.SEARCH].active == 0
            await asyncio.wait_for(engine.recall_vectors(_QUERY, sources={"local": None}), 5)
        finally:
            release.set()
            cleanup.set()
            await asyncio.gather(task, return_exceptions=True)
