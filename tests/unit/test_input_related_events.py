"""Related-event context follows published knowledge during isolated recovery."""

from __future__ import annotations

import asyncio
import json
from uuid import NAMESPACE_URL, uuid5

import pytest
from openai.types import CreateEmbeddingResponse

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.core.adapters.defaults import LanceDBVectorStore
from aimlab.sag.core.adapters.models import BulkResult, FailedItem
from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
from aimlab.sag.core.ai.embedding import EmbeddingClient
from aimlab.sag.observability import OperationEvent
from aimlab.sag.operations import DeleteSourceRequest, OperationContext, ProcessSourceRequest
from aimlab.sag.pipeline import (
    ArticleSource,
    CancellationToken,
    ChunkOptions,
    ExtractionExecutionOptions,
    ExtractionOptions,
    IndexOptions,
    RelatedEventContextOptions,
    SourceDescriptor,
)

_RANGE = "11111111-1111-1111-1111-111111111111"


def _config(tmp_path):
    return EngineConfig(
        data_dir=str(tmp_path / "data"),
        storage_mode="normal",
        llm=LLMConfig(api_key="local", model="local", max_retries=0),
        embedding=EmbeddingConfig(model="local", schema_dimensions=32, max_retries=0),
    )


def _request(name, content, *, related=False, source_name=None, token=1, replace=False):
    content = (
        f"{content}. Acme Corporation published a detailed technical report about "
        "the database migration and the verified deployment results for its research team."
    )
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id=name,
            idempotency_key=name,
            request_digest="a" * 64,
            owner_id="worker",
            fence_scope=_RANGE,
            fence_token=token,
            isolation="input",
        ),
        source=ArticleSource(
            content=content,
            descriptor=SourceDescriptor(
                data_source_id=_RANGE,
                source_id=str(uuid5(NAMESPACE_URL, source_name or name)),
                source_type="article",
            ),
        ),
        index_options=IndexOptions(
            vector_policy="disabled",
            replace_policy="replace_current" if replace else "reuse_if_same",
        ),
        extraction_options=ExtractionOptions(
            contract="minimal",
            execution=ExtractionExecutionOptions(max_concurrency=1),
            related_events=RelatedEventContextOptions(enabled=related, top_k=10),
        ),
    )


class _ModelInputs(list):
    before_response = None


@pytest.fixture
def model_inputs(monkeypatch):
    calls = _ModelInputs()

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

    async def generate(client, messages, **kwargs):
        payload = json.loads(messages[-1].content)["data"]
        calls.append(payload)
        if calls.before_response is not None:
            await calls.before_response(payload)
        text = " ".join(item["content"] for item in payload["items"])
        events = []
        for title in ("Published history", "Candidate knowledge", "Replacement knowledge"):
            if title in text:
                events.append(
                    {
                        "title": title,
                        "content": f"Acme reported {title}.",
                        "entities": [
                            {
                                "type": "organization",
                                "name": "Acme",
                                "description": "The reporting organization",
                            }
                        ],
                        "is_valid": True,
                    }
                )
        return {"type": "response", "data": {"items": events}}

    monkeypatch.setattr(EmbeddingClient, "_create_embeddings", embeddings)
    monkeypatch.setattr(BaseLLMClient, "chat_with_schema", generate)
    monkeypatch.setattr(LLMRetryClient, "chat_with_schema", generate)
    return calls


def _related_titles(call):
    return {event["title"] for event in call["meta"].get("related_events", [])}


async def test_related_context_excludes_unpublished_input(tmp_path, model_inputs):
    """Another input's physical vectors are not context until publication."""
    entered = asyncio.Event()
    release = asyncio.Event()

    async def hold_before_publication(event):
        if isinstance(event, OperationEvent) and event.checkpoint == "extracted":
            entered.set()
            await release.wait()

    async with (
        DataEngine(_config(tmp_path), data_source_id=_RANGE) as engine,
        DataEngine(
            _config(tmp_path), data_source_id=_RANGE, observer=hold_before_publication
        ) as other,
    ):
        seeded = await engine.process_source(_request("history", "Published history"))
        assert seeded.status == "succeeded", seeded.failure_message
        pending = asyncio.create_task(
            other.process_source(_request("candidate", "Candidate knowledge"))
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            result = await engine.process_source(_request("probe", "First probe", related=True))
            assert result.status == "succeeded", result.failure_message
            assert _related_titles(model_inputs[-1]) == {"Published history"}
        finally:
            release.set()
            await asyncio.wait_for(pending, timeout=10)

        result = await engine.process_source(_request("later", "Later probe", related=True))
        assert result.status == "succeeded", result.failure_message
        assert _related_titles(model_inputs[-1]) == {"Published history", "Candidate knowledge"}


async def test_resumed_input_reuses_success_and_recalls_newly_published_context(
    tmp_path, model_inputs
):
    """Successful chunks stay cached; unstarted chunks may use B after A pauses."""
    cancellation = CancellationToken()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def hold_model(payload):
        entered.set()
        await release.wait()

    model_inputs.before_response = hold_model
    request = _request("paused", "Probe")
    content = "\n\n".join(
        f"## Part {index}\n" + f"Evidence from section {index} describes the research. " * 30
        for index in range(3)
    )
    request = request.model_copy(
        update={
            "source": request.source.model_copy(update={"content": content}),
            "chunk_options": ChunkOptions(max_tokens=128),
            "extraction_options": request.extraction_options.model_copy(
                update={"related_events": RelatedEventContextOptions(enabled=True, top_k=10)}
            ),
        }
    )
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE) as engine:
        task = asyncio.create_task(engine.process_source(request, cancellation=cancellation))
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            cancellation.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=10)
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        paused = await engine.get_operation_status(request.context.operation_id)
        assert paused.extraction_progress["chunk_succeeded"] == 1
        assert paused.extraction_progress["chunk_pending"] > 0
        first_payload = model_inputs[0]
        assert _related_titles(first_payload) == set()

        model_inputs.before_response = None
        other = await engine.process_source(_request("published-b", "Candidate knowledge"))
        assert other.status == "succeeded", other.failure_message
        prior_calls = len(model_inputs)
        resumed = await engine.process_source(request)
        assert resumed.status == "succeeded", resumed.failure_message
        remaining = model_inputs[prior_calls:]
        assert len(remaining) == paused.extraction_progress["chunk_pending"]
        assert all(call["items"] != first_payload["items"] for call in remaining)
        assert all(_related_titles(call) == {"Candidate knowledge"} for call in remaining)


@pytest.mark.parametrize("replacement", [False, True], ids=["deleted", "replaced"])
async def test_related_context_rechecks_visibility_after_vector_recall(
    tmp_path, model_inputs, monkeypatch, replacement
):
    """Old SQL rows retained by failed cleanup cannot hydrate stale vector hits."""
    entered = asyncio.Event()
    release = asyncio.Event()
    original_query = LanceDBVectorStore.query
    original_delete = LanceDBVectorStore.delete

    async def hold_query(store, collection, request):
        hits = await original_query(store, collection, request)
        if collection == "event_vectors_wide":
            entered.set()
            await release.wait()
        return hits

    async def fail_event_cleanup(store, collection, ids):
        if collection == "event_vectors_wide":
            return BulkResult(
                failed_items=tuple(FailedItem(key, "provider unavailable") for key in ids)
            )
        return await original_delete(store, collection, ids)

    history = _request("history", "Published history")
    async with (
        DataEngine(_config(tmp_path), data_source_id=_RANGE) as engine,
        DataEngine(_config(tmp_path), data_source_id=_RANGE) as other,
    ):
        seeded = await engine.process_source(history)
        assert seeded.status == "succeeded", seeded.failure_message
        monkeypatch.setattr(LanceDBVectorStore, "query", hold_query)
        monkeypatch.setattr(LanceDBVectorStore, "delete", fail_event_cleanup)
        probe = asyncio.create_task(
            engine.process_source(_request("probe", "Probe during change", related=True))
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            if replacement:
                changed = await other.process_source(
                    _request(
                        "replacement",
                        "Replacement knowledge",
                        source_name="history",
                        token=2,
                        replace=True,
                    )
                )
                assert changed.status == "succeeded", changed.failure_message
                assert await other.reconcile_source(history.source.descriptor.source_id)
            else:
                changed = await other.delete_source(
                    DeleteSourceRequest(
                        context=history.context.model_copy(
                            update={
                                "operation_id": "delete",
                                "idempotency_key": "delete",
                                "fence_token": 2,
                            }
                        ),
                        data_source_id=_RANGE,
                        source_id=history.source.descriptor.source_id,
                    )
                )
                assert changed.status == "failed"
            release.set()
            result = await asyncio.wait_for(probe, timeout=10)
            assert result.status == "succeeded", result.failure_message
            assert _related_titles(model_inputs[-1]) == set()
        finally:
            release.set()
            if not probe.done():
                probe.cancel()
            await asyncio.gather(probe, return_exceptions=True)


@pytest.mark.parametrize("durable", [False, True], ids=["stages", "namespace-operation"])
async def test_default_related_context_keeps_published_legacy_knowledge(
    tmp_path, model_inputs, durable
):
    """Default operations and unmanaged stages still recall existing knowledge."""
    history = _request("history", "Published history")
    probe = _request("probe", "Legacy probe", related=True, token=2)
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE) as engine:
        for request in (history, probe):
            if durable:
                request = request.model_copy(
                    update={"context": request.context.model_copy(update={"isolation": None})}
                )
                result = await engine.process_source(request)
                assert result.status == "succeeded", result.failure_message
            else:
                chunks = await engine.ingest(request.source)
                await engine.extract(chunks, request.extraction_options)
        assert _related_titles(model_inputs[-1]) == {"Published history"}
