"""Three complete durable versions on real SQLite/LanceDB with deterministic AI."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import select

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.db.models import SAGOperation, SAGSourceManifest, SourceChunk, SourceEvent
from aimlab.sag.exceptions import ResourceBusyError
from aimlab.sag.operations import (
    OperationContext,
    ProcessSourceRequest,
    SourceReuseOptions,
)
from aimlab.sag.pipeline import ArticleSource, ChunkOptions, ExtractionOptions, SourceDescriptor
from aimlab.sag.pipeline.options import ExtractionLimits

DS = "11111111-1111-1111-1111-111111111111"


@pytest.fixture
async def reuse_engine(tmp_path, monkeypatch):
    llm_calls = []
    embed_calls = []
    from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
    from aimlab.sag.core.ai.embedding import EmbeddingClient

    async def chat(self, messages, response_schema=None, **kwargs):
        request = json.loads(messages[-1].content)
        llm_calls.append(request)
        content = request["data"]["items"][0]["content"]
        return {
            "type": "response",
            "data": {
                "items": [
                    {
                        "reason": "discard me",
                        "title": content[:20],
                        "content": content,
                        "references": [1],
                        "entities": [],
                        "children": [],
                    }
                ]
            },
        }

    async def embeddings(self, input_data, **kwargs):
        from types import SimpleNamespace

        texts = [input_data] if isinstance(input_data, str) else input_data
        embed_calls.extend(texts)
        return SimpleNamespace(
            data=[
                SimpleNamespace(
                    index=i,
                    embedding=[
                        int(hashlib.sha256(text.encode()).hexdigest()[j : j + 2], 16) / 255
                        for j in range(0, 64, 2)
                    ],
                )
                for i, text in enumerate(texts)
            ]
        )

    monkeypatch.setattr(BaseLLMClient, "chat_with_schema", chat)
    monkeypatch.setattr(LLMRetryClient, "chat_with_schema", chat)
    monkeypatch.setattr(EmbeddingClient, "_create_embeddings", embeddings)
    config = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "data"),
        llm=LLMConfig(api_key="local", model="fake-llm"),
        embedding=EmbeddingConfig(api_key="local", model="fake-embedding", schema_dimensions=32),
    )
    async with DataEngine(config, data_source_id=DS) as engine:
        yield engine, llm_calls, embed_calls


def _request(revision, body, previous=None, *, title="Document", extraction=None, reuse=True):
    source_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"reuse-source-{revision}"))
    content = (
        "# Stable\n\n"
        + ("Unchanged source fact. " * 10)
        + "\n\n# Edited\n\n"
        + (body + " changed source fact. ") * 10
    )
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id=f"reuse-{revision}",
            idempotency_key=f"reuse-{revision}",
            request_digest=hashlib.sha256(content.encode()).hexdigest(),
            fence_scope=DS,
            fence_token=revision,
            owner_id="test-worker",
        ),
        source=ArticleSource(
            content=content,
            descriptor=SourceDescriptor(
                data_source_id=DS,
                source_id=source_id,
                source_type="article",
                external_id="document",
                title=title,
            ),
        ),
        chunk_options=ChunkOptions(strategy="heading_strict", max_tokens=400),
        extraction_options=extraction
        or ExtractionOptions(contract="rich", limits=ExtractionLimits(min_entities_per_event=0)),
        reuse_options=SourceReuseOptions(
            baseline_source_id=previous,
            logical_source_id="document",
            reference_time=datetime(2026, 10, revision, tzinfo=UTC),
        )
        if reuse
        else None,
    )


@pytest.mark.parametrize("reuse", [False, True])
async def test_untitled_chunk_shares_its_body_vector_without_extra_embedding(reuse_engine, reuse):
    engine, _, embed_calls = reuse_engine
    request = _request(1, "plain", reuse=reuse)
    body = "A plain paragraph with a concrete fact about the turbine shaft."
    request = request.model_copy(
        update={
            "source": request.source.model_copy(update={"content": body}),
            "context": request.context.model_copy(
                update={"request_digest": hashlib.sha256(body.encode()).hexdigest()}
            ),
        }
    )
    result = await engine.process_source(request)
    assert result.status == "succeeded", result.failure_message
    (record,) = await engine.resources.vector.get_many(
        "source_chunks", result.result["chunk_ref"]["chunk_ids"]
    )
    assert not record.payload["heading"]
    assert embed_calls.count(body) == 1
    assert record.vectors["heading_vector"] == record.vectors["content_vector"]


@pytest.mark.parametrize("reuse", [False, True])
async def test_zero_embedding_never_publishes_a_ready_source(reuse_engine, monkeypatch, reuse):
    from aimlab.sag.core.ai.embedding import EmbeddingClient

    engine, _, embed_calls = reuse_engine
    original = EmbeddingClient._create_embeddings

    async def zero_embeddings(self, input_data, **kwargs):
        response = await original(self, input_data, **kwargs)
        for item in response.data:
            item.embedding = [0.0] * 32
        return response

    monkeypatch.setattr(EmbeddingClient, "_create_embeddings", zero_embeddings)
    request = _request(1, "alpha", reuse=reuse)
    result = await engine.process_source(request)
    assert embed_calls and result.status == "failed"
    async with engine._session_factory() as session:
        manifest = await session.get(SAGSourceManifest, (DS, request.source.descriptor.source_id))
        assert manifest is None or manifest.active_generation_id is None


async def test_bad_historical_body_is_recomputed_and_searchable(reuse_engine):
    from dataclasses import replace

    from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope
    from aimlab.sag.storage import valid_cosine_vector

    engine, _, embed_calls = reuse_engine
    first = await engine.process_source(_request(1, "alpha"))
    assert first.status == "succeeded"
    store = engine.resources.vector
    (old, *_) = await store.get_many("source_chunks", first.result["chunk_ref"]["chunk_ids"])
    # Simulate a row written by a previous release. Preserve its identity and provenance.
    damaged = replace(old, vectors={**old.vectors, "content_vector": [0.0] * 32})
    assert (await store.upsert("source_chunks", [damaged])).succeeded_ids == (old.id,)
    embed_calls.clear()
    second = await engine.process_source(_request(2, "alpha", first.source_id))
    assert second.status == "succeeded", second.failure_message
    summary = second.result["processing_summary"]
    assert summary["source_chunk_vector_fields_generated"] == 1
    assert summary["source_chunk_vector_fields_reused"] >= 1
    assert embed_calls == [old.payload["content"]]
    rows = await store.get_many("source_chunks", second.result["chunk_ref"]["chunk_ids"])
    assert rows and all(valid_cosine_vector(row.vectors["content_vector"], 32) for row in rows)
    repaired = next(row for row in rows if row.payload["content"] == old.payload["content"])
    assert repaired.vectors["content_vector"] == old.vectors["content_vector"]
    found = await engine.search(
        SearchRequest(
            query=old.payload["content"],
            scope=SearchScope(data_source_ids=(DS,), source_ids=(second.source_id,)),
            options=SearchOptions(strategy="vector", return_type="chunk"),
        )
    )
    assert any(hit.id == repaired.id for hit in found.chunks)


async def test_reuse_obeys_current_overlap_chunk_length_like_cold_extraction(reuse_engine):
    engine, llm_calls, _ = reuse_engine
    body = "alpha " * 61 + "end。\n\n验收合格"
    baseline = None
    for revision, overlap in enumerate((12, 0, 0), 1):
        request = _request(revision, body, previous=baseline if revision == 2 else None)
        request = request.model_copy(
            update={
                "source": request.source.model_copy(update={"content": body}),
                "chunk_options": ChunkOptions(
                    strategy="overlap", max_tokens=32, overlap_tokens=overlap
                ),
            }
        )
        source_id = request.source.descriptor.source_id
        if revision == 1:
            baseline = source_id
        llm_calls.clear()
        result = await engine.process_source(request)
        assert result.status == "succeeded", result.failure_message
        async with engine._session_factory() as session:
            chunks = (
                await session.scalars(
                    select(SourceChunk)
                    .where(SourceChunk.source_id == source_id)
                    .order_by(SourceChunk.rank)
                )
            ).all()
            event_chunks = (
                await session.scalars(
                    select(SourceEvent.chunk_id).where(SourceEvent.source_id == source_id)
                )
            ).all()
        assert len(chunks) >= 2
        assert all(chunk.chunk_length >= 20 for chunk in chunks[:-1])
        if revision == 1:
            assert chunks[-1].chunk_length >= 20
            assert set(event_chunks) == {chunk.id for chunk in chunks}
        else:
            assert chunks[-1].chunk_length == 4
            assert set(event_chunks) == {chunk.id for chunk in chunks[:-1]}
            reused = result.result["processing_summary"]["extraction_reused"]
            # Other chunk inputs may also change as the overlap budget changes.
            if revision == 3:
                assert reused == 0
            assert len(llm_calls) + reused == len(chunks) - 1


async def test_three_versions_reuse_computation_and_rebind_all_ids(reuse_engine):
    engine, llm_calls, embed_calls = reuse_engine
    assert engine.capabilities().source_result_reuse
    previous = None
    for revision, body in enumerate(["alpha", "beta", "gamma"], 1):
        request = _request(revision, body, previous)
        source_id = request.source.descriptor.source_id
        before = len(llm_calls)
        result = await engine.process_source(request)
        assert result.status == "succeeded", (result.failure_code, result.failure_message)
        summary = result.result["processing_summary"]
        assert (
            summary["extraction_total"]
            == summary["extraction_reused"] + summary["extraction_generated"]
        )
        assert len(llm_calls) - before == summary["extraction_generated"]
        if previous:
            assert summary["extraction_reused"] >= 1
            assert summary["source_chunk_vector_fields_reused"] >= 1
            assert summary["event_vector_fields_reused"] >= 1
        async with engine._session_factory() as session:
            chunks = list(
                (
                    await session.execute(
                        select(SourceChunk).where(SourceChunk.source_id == source_id)
                    )
                ).scalars()
            )
            events = list(
                (
                    await session.execute(
                        select(SourceEvent).where(SourceEvent.source_id == source_id)
                    )
                ).scalars()
            )
            refs = {ref for chunk in chunks for ref in chunk.references}
            assert all(event.references and set(event.references) <= refs for event in events)
            assert all(chunk.extra_data.get("sag_reuse_v1") for chunk in chunks)
            assert all(event.generation_id == result.generation_id for event in events)
        status = await engine.get_operation_status(result.operation_id)
        assert status.result["processing_summary"] == summary
        assert "sag_reuse_v1" not in json.dumps(
            (await engine.read_outline(source_id)).model_dump(mode="json")
        )
        for chunk in chunks:
            record = await engine.read_chunk(source_id, chunk.id)
            assert "sag_reuse_v1" not in json.dumps(record.model_dump(mode="json"))
        previous = source_id


@pytest.mark.parametrize("window", ["indexed", "extract_prepared", "extracted", "ready"])
async def test_resume_after_side_effect_never_repeats_saved_values(
    reuse_engine, monkeypatch, window
):
    engine, llm_calls, embed_calls = reuse_engine
    first = await engine.process_source(_request(1, "alpha"))
    request = _request(2, "beta", first.source_id)
    initial_llm, initial_embed = len(llm_calls), len(embed_calls)
    store = engine._operations()
    checkpoint = store.checkpoint
    complete = store.complete_process

    async def crash_checkpoint(request, target, *args, **kwargs):
        if target.value == window:
            raise ResourceBusyError("checkpoint temporarily unavailable after side effects")
        return await checkpoint(request, target, *args, **kwargs)

    async def crash_complete(*args, **kwargs):
        raise ResourceBusyError("publication storage temporarily unavailable")

    if window == "ready":
        monkeypatch.setattr(store, "complete_process", crash_complete)
    else:
        monkeypatch.setattr(store, "checkpoint", crash_checkpoint)
    failed = await engine.process_source(request)
    assert failed.status == "failed" and failed.retryable
    async with engine._session_factory() as session:
        manifest = await session.get(SAGSourceManifest, (DS, first.source_id))
        assert manifest.active_generation_id == first.generation_id
        state = await session.get(SAGOperation, request.context.operation_id)
        assert state.work_payload["reuse_state"]["vectors"]
    # Baseline records can vanish; compensation may still read current candidate records.
    if window in {"extracted", "ready"}:
        vector_store = engine._repositories.events.vector_store
        original_read = vector_store.get_many

        async def without_baseline(collection, ids):
            records = await original_read(collection, ids)
            return [
                record
                for record in records
                if record.payload.get("generation_id") != first.generation_id
            ]

        monkeypatch.setattr(vector_store, "get_many", without_baseline)
    monkeypatch.setattr(store, "checkpoint", checkpoint)
    monkeypatch.setattr(store, "complete_process", complete)
    result = await engine.process_source(request)
    assert result.status == "succeeded", (result.failure_code, result.failure_message)
    summary = result.result["processing_summary"]
    assert len(llm_calls) - initial_llm == summary["extraction_generated"]
    assert (
        len(embed_calls) - initial_embed
        == summary["source_chunk_vector_fields_generated"]
        + summary["event_vector_fields_generated"]
    )
    if window == "extract_prepared":
        assert result.result["processing_summary"]["checkpoint_restored"] >= 1


async def test_input_title_invalidates_extraction_but_vectors_match_independently(reuse_engine):
    engine, llm_calls, embed_calls = reuse_engine
    first = await engine.process_source(_request(1, "alpha"))
    before = len(llm_calls)
    second = await engine.process_source(
        _request(2, "alpha", first.source_id, title="Changed document title")
    )
    assert second.status == "succeeded"
    summary = second.result["processing_summary"]
    assert summary["extraction_reused"] == 0
    assert len(llm_calls) - before == summary["extraction_generated"]
    assert summary["source_chunk_vector_fields_generated"] == 0
    assert summary["event_vector_fields_generated"] == 0


async def test_legacy_baseline_cold_misses_and_next_generation_creates_artifacts(reuse_engine):
    engine, *_ = reuse_engine
    first = await engine.process_source(_request(1, "alpha", reuse=False))
    assert "processing_summary" not in first.result
    second = await engine.process_source(_request(2, "alpha", first.source_id))
    assert second.status == "succeeded"
    assert second.result["processing_summary"]["extraction_reused"] == 0
    third = await engine.process_source(_request(3, "alpha", second.source_id))
    assert third.status == "succeeded"
    assert third.result["processing_summary"]["extraction_generated"] == 0


async def test_budget_exhaustion_recomputes_complete_candidate(reuse_engine, monkeypatch):
    import aimlab.sag._reuse_artifacts as codec

    engine, llm_calls, _ = reuse_engine
    first = await engine.process_source(_request(1, "alpha"))
    monkeypatch.setattr(codec, "MAX_REUSE_SNAPSHOT_BYTES", 2048)
    second = await engine.process_source(_request(2, "beta", first.source_id))
    assert second.status == "succeeded", (second.failure_code, second.failure_message)
    assert second.result["processing_summary"]["extraction_generated"] >= 1
    assert any(
        item["reason"] == "snapshot_budget_exceeded"
        for item in second.result["processing_summary"]["miss_reasons"]
    )


async def test_optional_heading_provider_failure_keeps_publication_valid(reuse_engine, monkeypatch):
    from aimlab.sag.core.ai.embedding import EmbeddingClient

    engine, *_ = reuse_engine
    original = EmbeddingClient._create_embeddings

    async def fail_heading(self, input_data, **kwargs):
        if any(text in {"Stable", "Edited"} for text in input_data):
            raise ValueError("optional heading unavailable")
        return await original(self, input_data, **kwargs)

    monkeypatch.setattr(EmbeddingClient, "_create_embeddings", fail_heading)
    result = await engine.process_source(_request(1, "alpha"))
    assert result.status == "succeeded", (result.failure_code, result.failure_message)
    records = await engine.resources.vector.get_many(
        "source_chunks", result.result["chunk_ref"]["chunk_ids"]
    )
    assert records and all(record.payload["heading"] for record in records)
    assert all("heading_vector" not in record.vectors for record in records)


async def test_old_artifact_with_out_of_range_input_mapping_is_safe_miss(reuse_engine):
    engine, llm_calls, _ = reuse_engine
    first = await engine.process_source(_request(1, "alpha"))
    async with engine._session_factory() as session:
        chunks = list(
            (
                await session.execute(
                    select(SourceChunk).where(SourceChunk.source_id == first.source_id)
                )
            ).scalars()
        )
        for chunk in chunks:
            extra = json.loads(json.dumps(chunk.extra_data))
            for artifact_pass in extra["sag_reuse_v1"]["extraction"]["passes"]:
                artifact_pass["ordinals"] = [999]
            chunk.extra_data = extra
        await session.commit()
    before = len(llm_calls)
    result = await engine.process_source(_request(2, "alpha", first.source_id))
    assert result.status == "succeeded", (result.failure_code, result.failure_message)
    summary = result.result["processing_summary"]
    assert summary["extraction_reused"] == 0
    assert len(llm_calls) - before == summary["extraction_generated"]
