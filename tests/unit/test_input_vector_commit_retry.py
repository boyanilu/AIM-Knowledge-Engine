"""Guarded prepared commits recover temporary vector outages without another extraction."""

from __future__ import annotations

from uuid import uuid4

import pytest
from openai.types import CreateEmbeddingResponse
from sqlalchemy import select

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.core.adapters.models import Filter, VectorQuery
from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
from aimlab.sag.core.ai.embedding import EmbeddingClient
from aimlab.sag.db import Entity, EventEntity, SourceEvent
from aimlab.sag.exceptions import AIAuthError, AITransientError, ResourceBusyError, StorageError
from aimlab.sag.operations import OperationContext, ProcessSourceRequest
from aimlab.sag.pipeline import (
    ExtractionExecutionOptions,
    ExtractionOptions,
    IndexOptions,
    SourceDescriptor,
    TextSource,
)


@pytest.fixture
def models(monkeypatch):
    calls = []

    async def generate(client, messages, **kwargs):
        calls.append(messages)
        return {
            "type": "response",
            "data": {
                "items": [
                    {
                        "title": f"Migration phase {index}",
                        "content": f"Acme completed migration phase {index}.",
                        "entities": [
                            {
                                "type": "organization",
                                "name": "Acme",
                                "description": "The migration owner",
                            },
                            {
                                "type": "organization",
                                "name": " acme ",
                                "description": "The production owner",
                            },
                        ],
                        "is_valid": True,
                    }
                    for index in range(2)
                ]
            },
        }

    async def embeddings(client, input_data, **kwargs):
        texts = [input_data] if isinstance(input_data, str) else input_data
        return CreateEmbeddingResponse(
            object="list",
            model="local",
            data=[
                {"object": "embedding", "index": index, "embedding": [1.0] * 32}
                for index in range(len(texts))
            ],
            usage={"prompt_tokens": 1, "total_tokens": 1},
        )

    monkeypatch.setattr(BaseLLMClient, "chat_with_schema", generate)
    monkeypatch.setattr(LLMRetryClient, "chat_with_schema", generate)
    monkeypatch.setattr(EmbeddingClient, "_create_embeddings", embeddings)
    return calls


def _config(tmp_path):
    return EngineConfig(
        data_dir=str(tmp_path / "data"),
        storage_mode="normal",
        llm=LLMConfig(api_key="local", model="local", max_retries=0),
        embedding=EmbeddingConfig(model="local", schema_dimensions=32, max_retries=0),
    )


def _request(data_source_id, *, isolated=True, vector_batch_size=50, embedding_batch_size=10):
    operation_id = str(uuid4())
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id=operation_id,
            idempotency_key=operation_id,
            request_digest="a" * 64,
            fence_scope=data_source_id,
            fence_token=1,
            owner_id="worker",
            isolation="input" if isolated else None,
        ),
        source=TextSource(
            text="Acme completed the migration and verified every production service. " * 10,
            descriptor=SourceDescriptor(
                data_source_id=data_source_id,
                source_id=str(uuid4()),
                source_type="text",
            ),
        ),
        index_options=IndexOptions(vector_policy="disabled"),
        extraction_options=ExtractionOptions(
            contract="minimal",
            enable_article_summary=False,
            enable_parent_summary=False,
            execution=ExtractionExecutionOptions(
                vector_batch_size=vector_batch_size, embedding_batch_size=embedding_batch_size
            ),
        ),
    )


async def _relations(engine, request):
    async with engine._session_factory() as session:
        event_ids = set(
            (
                await session.scalars(
                    select(SourceEvent.id).where(
                        SourceEvent.source_id == request.source.descriptor.source_id
                    )
                )
            ).all()
        )
        associations = set(
            (
                await session.execute(
                    select(EventEntity.id, EventEntity.entity_id).where(
                        EventEntity.event_id.in_(event_ids)
                    )
                )
            ).all()
        )
    return event_ids, associations


def _inject_partial_failure(
    monkeypatch, engine, repository_name, *, permanent=False, mixed=False, unknown=False
):
    repository = getattr(engine._repositories, repository_name)
    vector = repository.vector_store
    original = vector.upsert
    attempted = []

    async def unavailable(collection, records):
        if collection == repository.INDEX_NAME:
            if not attempted:
                attempted.extend(record.id for record in records)
                await original(collection, records[:1])
            if unknown:
                raise RuntimeError("unclassified vector write failure")
            retryable = not permanent and not (mixed and records[0].id == attempted[0])
            raise StorageError("injected vector write failure", retryable=retryable)
        return await original(collection, records)

    monkeypatch.setattr(vector, "upsert", unavailable)
    return original, attempted


@pytest.mark.parametrize("repository_name", ["events", "event_entities"])
async def test_prepared_retry_preserves_shared_entities_and_stable_results(
    tmp_path, monkeypatch, models, committed_receipt, repository_name
):
    data_source_id = str(uuid4())
    a, b = _request(data_source_id), _request(data_source_id)
    async with DataEngine(_config(tmp_path), data_source_id=data_source_id) as engine:
        original, attempted = _inject_partial_failure(monkeypatch, engine, repository_name)
        first = await engine.process_source(a)
        assert attempted, first.model_dump_json()
        assert first.status == "failed" and first.retryable is True
        assert first.checkpoint == "extract_prepared"
        first_events, first_associations = await _relations(engine, a)
        assert len(first_events) == len(first_associations) == 2
        candidate = await engine.source_state(a.source.descriptor.source_id)
        assert candidate is None or (candidate.status != "ready" and candidate.event_count == 0)

        monkeypatch.setattr(engine._resources.vector, "upsert", original)

    async with DataEngine(_config(tmp_path), data_source_id=data_source_id) as engine:
        published_b = await engine.process_source(b)
        assert published_b.status == "succeeded"
        b_relations = await _relations(engine, b)
        calls_before_resume = len(models)
        resumed = await engine.process_source(a)
        assert resumed.status == "succeeded", resumed.failure_message
        committed = await committed_receipt(engine, resumed)
        assert len(models) == calls_before_resume
        assert await _relations(engine, a) == (first_events, first_associations)
        assert await _relations(engine, b) == b_relations
        published_a = await engine.source_state(a.source.descriptor.source_id)
        assert published_a.status == "ready" and published_a.event_count == 2
        published_b = await engine.source_state(b.source.descriptor.source_id)
        assert published_b.status == "ready" and published_b.event_count == 2
        assert await engine.process_source(a) == committed
        assert len(models) == calls_before_resume

        async with engine._session_factory() as session:
            entities = set((await session.scalars(select(Entity.id))).all())
        assert len(entities) == 1
        expected = {
            "events": first_events | b_relations[0],
            "event_entities": {row[0] for row in first_associations | b_relations[1]},
            "entities": entities,
        }
        for name, ids in expected.items():
            repository = getattr(engine._repositories, name)
            hits = await repository.vector_store.query(
                repository.INDEX_NAME,
                VectorQuery(filters=Filter.eq("data_source_id", data_source_id), limit=100),
            )
            assert {hit.id for hit in hits} == ids


@pytest.mark.parametrize("failure", ["transient", "mixed", "unknown", "legacy"])
async def test_event_embedding_retry_uses_all_final_errors(tmp_path, monkeypatch, models, failure):
    data_source_id = str(uuid4())
    request = _request(data_source_id, isolated=failure != "legacy", embedding_batch_size=1)
    async with DataEngine(_config(tmp_path), data_source_id=data_source_id) as engine:
        embedding = engine.resources.embedding
        batch, single = embedding.batch_generate, embedding.generate
        vector = engine.resources.vector
        write = vector.upsert
        attempted, writes = [], []

        async def batch_failure(texts):
            if texts[0].startswith("Migration phase"):
                raise AITransientError("provider busy")
            return await batch(texts)

        async def fallback(text):
            attempted.append(text)
            if text == "Migration phase 1":
                raise AITransientError("rate limited")
            if failure == "mixed":
                raise AIAuthError("unauthorized")
            if failure == "unknown":
                raise RuntimeError("unclassified")
            return await single(text)

        async def observe_write(collection, records):
            if collection == engine._repositories.events.INDEX_NAME:
                writes.append(collection)
            return await write(collection, records)

        monkeypatch.setattr(embedding, "batch_generate", batch_failure)
        monkeypatch.setattr(embedding, "generate", fallback)
        monkeypatch.setattr(vector, "upsert", observe_write)
        first = await engine.process_source(request)
        assert {"Migration phase 0", "Migration phase 1"} <= set(attempted)
        assert first.status == "failed" and first.checkpoint == "extract_prepared"
        assert first.retryable is (failure == "transient")
        assert not writes
        calls = len(models)

    # A new instance must resume the prepared commit without another extraction.
    async with DataEngine(_config(tmp_path), data_source_id=data_source_id) as engine:
        result = await engine.process_source(request)
        assert result.status == ("succeeded" if failure == "transient" else "failed")
        assert len(models) == calls


@pytest.mark.parametrize(
    ("repository", "failure"),
    [
        ("entities", "transient"),
        ("entities", "legacy"),
        ("event_entities", "partial"),
        ("event_entities", "mixed"),
        ("event_entities", "provider_busy"),
        ("event_entities", "provider_rejected"),
    ],
)
async def test_entity_embedding_retry_uses_final_failures(
    tmp_path, monkeypatch, models, committed_receipt, repository, failure
):
    data_source_id = str(uuid4())
    request = _request(data_source_id, isolated=failure != "legacy", embedding_batch_size=1)
    async with DataEngine(_config(tmp_path), data_source_id=data_source_id) as engine:
        embedding = engine.resources.embedding
        batch, single = embedding.batch_generate, embedding.generate
        batches, fallbacks = [], []

        async def batch_failure(texts):
            target = "Acme" if repository == "entities" else "owner"
            if target not in texts[0]:
                return await batch(texts)
            batches.append(texts)
            if failure == "provider_rejected" and len(batches) == 1:
                raise AIAuthError("unauthorized")
            if failure.startswith("provider_"):
                raise AITransientError("provider busy")
            raise ResourceBusyError("batch unavailable")

        async def fallback(text):
            fallbacks.append(text)
            if len(fallbacks) == 1:
                if failure == "mixed":
                    raise StorageError("invalid input", retryable=False)
                if failure == "partial":
                    return await single(text)
            raise ResourceBusyError("item unavailable")

        monkeypatch.setattr(embedding, "batch_generate", batch_failure)
        monkeypatch.setattr(embedding, "generate", fallback)
        first = await engine.process_source(request)
        assert batches
        assert len(fallbacks) == (0 if failure.startswith("provider_") else len(batches))
        assert first.status == "failed" and first.checkpoint == "extract_prepared"
        retryable = failure in {"transient", "partial", "provider_busy"}
        assert first.retryable is retryable
        saved = await committed_receipt(engine, first)
        calls = len(models)
        relations = await _relations(engine, request)

    async with DataEngine(_config(tmp_path), data_source_id=data_source_id) as engine:
        replay = await engine.process_source(request)
        assert len(models) == calls
        if retryable:
            assert replay.status == "succeeded" and replay.attempts == 2
            assert await _relations(engine, request) == relations
        else:
            assert replay == saved


@pytest.mark.parametrize("failure", ["permanent", "mixed", "mixed_batches", "unknown", "legacy"])
async def test_vector_retry_does_not_promote_permanent_or_legacy_failure(
    tmp_path, monkeypatch, models, failure
):
    data_source_id = str(uuid4())
    request = _request(
        data_source_id,
        isolated=failure != "legacy",
        vector_batch_size=1 if failure == "mixed_batches" else 50,
    )
    async with DataEngine(_config(tmp_path), data_source_id=data_source_id) as engine:
        original, attempted = _inject_partial_failure(
            monkeypatch,
            engine,
            "events",
            permanent=failure == "permanent",
            mixed=failure in {"mixed", "mixed_batches"},
            unknown=failure == "unknown",
        )
        first = await engine.process_source(request)
        assert attempted, first.model_dump_json()
        assert first.status == "failed" and first.retryable is False
        calls_before = len(models)
        monkeypatch.setattr(engine._resources.vector, "upsert", original)
        replayed = await engine.process_source(request)
        assert replayed.status == "failed" and replayed.retryable is False
        assert replayed.operation_id == first.operation_id
        assert len(models) == calls_before
