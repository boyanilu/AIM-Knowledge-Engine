"""End-to-end manifest filtering, embedding reuse and search admission."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from aimlab.sag import DataEngine, EngineConfig, SearchEvent, SearchOutcome
from aimlab.sag.config import EmbeddingConfig, LLMConfig, RuntimeLimits
from aimlab.sag.core.adapters import VectorHit, VectorRecord
from aimlab.sag.db.models import SAGDataSourceManifest, SAGSourceManifest
from aimlab.sag.exceptions import InvalidInputError
from aimlab.sag.pipeline import SearchStageError
from aimlab.sag.runtime import RuntimeResource

_QUERY = [1.0, 0.0] * 8
_WEAKER = [0.8, 0.6] * 8


@pytest.fixture
async def recall_engine(tmp_path):
    observed = []
    config = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path),
        llm=LLMConfig(model="offline", api_key="not-used"),
        embedding=EmbeddingConfig(model="offline", schema_dimensions=len(_QUERY)),
        runtime_limits=RuntimeLimits(search_concurrency=1),
    )
    engine = DataEngine(config, observer=observed.append, health_check=False)
    await engine.init_schema()
    async with engine:
        yield engine, observed


async def test_recall_filters_each_partition_and_generation_before_top_k(
    recall_engine, monkeypatch
):
    engine, observed = recall_engine
    async with engine.resources.relational.session_factory().begin() as session:
        session.add(SAGDataSourceManifest(data_source_id="inactive", active=False))
        for source, status, generation in (("doc", "ready", "new"), ("gone", "deleted", None)):
            session.add(
                SAGSourceManifest(
                    data_source_id="first",
                    source_id=source,
                    source_type="ARTICLE",
                    active_generation_id=generation,
                    status=status,
                    operation_id=source,
                    fence_scope=source,
                    fence_token=1,
                )
            )
    rows = [
        ("obsolete", "first", "doc", "old", _QUERY),
        ("superseded", "first", "doc", None, _QUERY),
        ("unpublished", "first", "gone", None, _QUERY),
        ("wrong-scope", "second", "doc", None, _QUERY),
        ("orphan", "second", "legacy", "new", _QUERY),
        ("hidden", "inactive", "legacy", None, _QUERY),
        ("current", "first", "doc", "new", _WEAKER),
        ("imported", "second", "legacy", None, _WEAKER),
    ]
    for collection in ("source_chunks", "event_vectors_wide"):
        records = []
        for record_id, partition, source, generation, vector in rows:
            payload = {
                "data_source_id": partition,
                "source_id": source,
                "generation_id": generation,
            }
            vectors = {"content_vector": vector}
            if collection == "event_vectors_wide":
                vectors["title_vector"] = vector
            records.append(VectorRecord(record_id, payload, vectors))
        receipt = await engine.resources.vector.upsert(collection, records)
        assert receipt.success_count == len(rows)
        await engine.resources.vector.publish((collection,))

    embed = AsyncMock(return_value=_QUERY)
    monkeypatch.setattr(engine.resources.embedding, "generate", embed)
    sources = {"first": ("doc", "gone"), "second": ("legacy",), "inactive": None}
    chunks = await engine.recall_vectors(_QUERY, sources=sources, top_k=2)
    assert not chunks.title
    events = await engine.recall_vectors(
        "search",
        sources=sources,
        return_type="event",
        top_k=2,
    )
    embed.assert_awaited_once_with("search")
    for channel in (chunks.content, events.content, events.title):
        assert {hit.id for hit in channel} == {"current", "imported"}
    assert [(e.return_type, e.result_count) for e in observed if isinstance(e, SearchEvent)] == [
        ("chunk", 2),
        ("event", 2),
    ]
    assert not (await engine.recall_vectors("unused", sources={"first": ()})).content
    assert not (await engine.recall_vectors("unused", sources={"inactive": None})).content
    embed.assert_awaited_once()


async def test_recall_observes_failures_and_rejects_out_of_scope_hits(recall_engine, monkeypatch):
    engine, observed = recall_engine
    bad = VectorHit("wrong", 1.0, {"data_source_id": "one", "source_id": "b"})
    store = AsyncMock(return_value=[bad])
    monkeypatch.setattr(engine.resources.vector, "query", store)
    allowed = {"one": ("a",), "two": ("b",)}
    with pytest.raises(InvalidInputError):
        await engine.recall_vectors([float("nan")] * 16, sources=allowed)
    store.assert_not_called()
    with pytest.raises(SearchStageError, match="outside"):
        await engine.recall_vectors(_QUERY, sources=allowed)
    assert [e.outcome for e in observed if isinstance(e, SearchEvent)] == [
        SearchOutcome.REQUEST_REJECTED,
        SearchOutcome.EXECUTION_FAILED,
    ]
    assert engine.runtime_snapshot[RuntimeResource.SEARCH].active == 0


async def test_recall_shares_search_budget_and_releases_it_on_cancellation(
    recall_engine, monkeypatch
):
    engine, _ = recall_engine
    started, finish = asyncio.Event(), asyncio.Event()

    async def query(*_):
        started.set()
        await finish.wait()
        return []

    monkeypatch.setattr(engine.resources.vector, "query", query)

    async def recall():
        return await engine.recall_vectors(_QUERY, sources={"one": None})

    first = asyncio.create_task(recall())
    await asyncio.wait_for(started.wait(), timeout=5)
    second = asyncio.create_task(recall())
    try:
        await asyncio.sleep(0)
        snapshot = engine.runtime_snapshot[RuntimeResource.SEARCH]
        assert snapshot.active == snapshot.waiting == 1
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        finish.set()
        await asyncio.wait_for(second, timeout=5)
        assert engine.runtime_snapshot[RuntimeResource.SEARCH].active == 0
    finally:
        finish.set()
        await asyncio.gather(first, second, return_exceptions=True)
