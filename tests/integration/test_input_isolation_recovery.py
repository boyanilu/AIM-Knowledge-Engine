"""Input isolation against real SQL transactions; model calls are unnecessary.

PostgreSQL uses an explicitly supplied disposable test endpoint. Set
SAG_ISOLATION_TEST_PG_PORT for the local sag_isolation database/user; no ambient
production connection settings are read. SQLite always runs. Set
SAG_ISOLATION_TEST_REAL_LEASE=1 to run the real 30-second lease qualification.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest
from input_isolation_models import local_models
from sqlalchemy import select

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig, RelationalConfig
from aimlab.sag.db import SourceChunk, SourceEvent
from aimlab.sag.exceptions import StaleFenceError
from aimlab.sag.modules.extract.config import ExtractConfig, ExtractionWritePlan
from aimlab.sag.modules.extract.saver import EventSaver
from aimlab.sag.operations import (
    DeleteDataSourceRequest,
    DeleteSourceRequest,
    OperationContext,
    ProcessSourceRequest,
)
from aimlab.sag.pipeline import SourceDescriptor, TextSource

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
async def processing_env(tmp_path, request):
    relational = None
    if request.param == "postgres":
        port = os.getenv("SAG_ISOLATION_TEST_PG_PORT")
        if not port:
            pytest.skip("disposable PostgreSQL endpoint not explicitly configured")
        relational = RelationalConfig(
            provider="postgres",
            host="127.0.0.1",
            port=int(port),
            user="sag_isolation",
            password="local-test-only",
            database="sag_isolation",
        )
    with local_models() as models:
        config = EngineConfig(
            storage_mode="normal",
            data_dir=str(tmp_path / "data"),
            relational=relational,
            llm=LLMConfig(api_key="local", model="local", base_url=models.base_url, max_retries=0),
            embedding=EmbeddingConfig(
                api_key="local",
                model="local",
                base_url=models.base_url,
                schema_dimensions=32,
            ),
        )
        data_source_id = str(uuid4())
        engine = DataEngine(config, data_source_id=data_source_id)
        if relational is not None:
            await engine.init_schema()
        async with engine:
            yield engine, config, models


def _processing_request(engine, *, source_id=None, token=1):
    from aimlab.sag.pipeline import ChunkOptions, ExtractionOptions

    operation_id = str(uuid4())
    text = "\n\n".join(
        f"# Project {i}\nAcme Corporation completed the database migration for project {i}. "
        + "The engineers verified the results. " * 30
        for i in range(3)
    )
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id=operation_id,
            idempotency_key=operation_id,
            request_digest="b" * 64,
            fence_scope=engine._data_source_id,
            fence_token=token,
            owner_id="worker",
            lease_seconds=30,
            isolation="input",
        ),
        source=TextSource(
            text=text,
            descriptor=SourceDescriptor(
                data_source_id=engine._data_source_id,
                source_id=source_id or str(uuid4()),
                source_type="text",
                title="Acme projects",
            ),
        ),
        chunk_options=ChunkOptions(strategy="heading_strict", max_tokens=128),
        extraction_options=ExtractionOptions(
            contract="minimal",
            enable_article_summary=False,
            enable_parent_summary=False,
            execution={"max_concurrency": 1},
        ),
    )


async def _visible_chunks(engine, request):
    from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope

    result = await engine.search(
        SearchRequest(
            query="Acme",
            scope=SearchScope(
                data_source_ids=(request.context.fence_scope,),
                source_ids=(request.source.descriptor.source_id,),
            ),
            options=SearchOptions(strategy="vector", top_k=50, return_type="chunk"),
        )
    )
    return {hit.id for hit in result.chunks}


@pytest.mark.parametrize(
    "fault",
    ["partial_vector", "partial_event_vectors", "before_activation", "lost_commit_response"],
)
@pytest.mark.parametrize("isolated", [False, True])
async def test_faulted_candidate_is_hidden_and_replay_obeys_retryability(
    processing_env, monkeypatch, committed_receipt, fault, isolated
):
    from aimlab.sag.exceptions import StorageError

    engine, _, models = processing_env
    request = _processing_request(engine)
    if not isolated:
        request = request.model_copy(
            update={"context": request.context.model_copy(update={"isolation": None})}
        )
    store = engine._operations()
    vector = engine._repositories.source_chunks.vector_store
    commit = store.complete_process
    upsert = vector.upsert
    fault_calls = 0

    async def partial(collection, records):
        nonlocal fault_calls
        failed_collection = (
            engine._repositories.source_chunks.INDEX_NAME
            if fault == "partial_vector"
            else engine._repositories.events.INDEX_NAME
        )
        if collection == failed_collection:
            fault_calls += 1
            await upsert(collection, records[:1])
            raise StorageError("injected partial vector write", retryable=True)
        return await upsert(collection, records)

    async def activation(*args, **kwargs):
        nonlocal fault_calls
        fault_calls += 1
        if fault == "before_activation":
            raise StorageError("injected pre-activation outage", retryable=True)
        await commit(*args, **kwargs)
        raise StorageError("injected lost commit response", retryable=True)

    if fault in {"partial_vector", "partial_event_vectors"}:
        monkeypatch.setattr(vector, "upsert", partial)
    else:
        monkeypatch.setattr(store, "complete_process", activation)
    first = await engine.process_source(request)
    assert fault_calls > 0
    if fault == "lost_commit_response":
        assert first.status == "succeeded"
        assert await _visible_chunks(engine, request)
    else:
        assert first.status == "failed"
        assert first.retryable is (fault != "partial_event_vectors" or isolated)
        assert not await _visible_chunks(engine, request)
        candidate = await engine.source_state(request.source.descriptor.source_id)
        assert candidate is None or (candidate.status != "ready" and candidate.chunk_count == 0)
    calls_before_resume = len(models.calls)
    monkeypatch.setattr(vector, "upsert", upsert)
    monkeypatch.setattr(store, "complete_process", commit)
    resumed = await engine.process_source(request)
    if fault == "partial_event_vectors" and not isolated:
        # Default callers retain the existing non-retryable vector-error classification.
        assert first.checkpoint == "extract_prepared"
        assert resumed.status == "failed" and resumed.retryable is False
        assert resumed.operation_id == first.operation_id
        assert resumed.checkpoint == first.checkpoint
        assert len(models.calls) == calls_before_resume
        assert not await _visible_chunks(engine, request)
        return
    assert resumed.status == "succeeded", resumed.failure_message
    committed = await committed_receipt(engine, resumed)
    if fault != "partial_vector":
        assert len(models.calls) == calls_before_resume
    assert resumed.result["event_ref"]["event_ids"]
    assert await _visible_chunks(engine, request) == set(resumed.result["chunk_ref"]["chunk_ids"])
    calls_after_resume = len(models.calls)
    assert await engine.process_source(request) == committed
    assert len(models.calls) == calls_after_resume
    async with engine._session_factory() as session:
        events = (
            await session.scalars(
                select(SourceEvent.id).where(
                    SourceEvent.data_source_id == request.context.fence_scope,
                    SourceEvent.source_id == request.source.descriptor.source_id,
                )
            )
        ).all()
    assert set(events) == set(resumed.result["event_ref"]["event_ids"])


_WORKER = """
import asyncio
import sys
from pathlib import Path
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.operations import ProcessSourceRequest

async def main():
    config = EngineConfig.model_validate_json(Path(sys.argv[1]).read_text())
    request = ProcessSourceRequest.model_validate_json(Path(sys.argv[2]).read_text())
    async def observer(event):
        if event.kind == 'checkpoint' and event.checkpoint == sys.argv[4]:
            Path(sys.argv[3]).write_text(event.checkpoint)
            await asyncio.Event().wait()
    async with DataEngine(config, data_source_id=request.context.fence_scope, observer=observer) as engine:
        Path(sys.argv[3] + ".ready").touch()
        result = await engine.process_source(request)
        Path(sys.argv[3] + '.result').write_text(result.model_dump_json())
asyncio.run(main())
"""


@pytest.mark.parametrize("kill_at", ["successful_chunk", "extract_prepared"])
async def test_killed_worker_keeps_successful_work_and_b_does_not_invalidate_a(
    processing_env, tmp_path, committed_receipt, kill_at
):
    import json
    import subprocess
    import sys
    from collections import Counter
    from time import monotonic

    engine, config, models = processing_env
    request = _processing_request(engine)
    config_file = tmp_path / "worker-config.json"
    request_file = tmp_path / "worker-request.json"
    marker = tmp_path / "worker-checkpoint"
    config_file.write_text(config.model_dump_json())
    request_file.write_text(request.model_dump_json())
    if kill_at == "successful_chunk":
        models.block_at = 2
    with (tmp_path / "worker.log").open("w") as output:
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _WORKER,
                str(config_file),
                str(request_file),
                str(marker),
                kill_at,
            ],
            stdout=output,
            stderr=output,
        )
        try:
            # A cold Windows interpreter may spend longer than a lease just importing
            # the engine. Start the checkpoint deadline only when the worker is ready.
            ready = marker.with_suffix(".ready")
            startup_deadline = monotonic() + 90
            while not ready.exists():
                assert process.poll() is None, (tmp_path / "worker.log").read_text()
                if monotonic() >= startup_deadline:
                    pytest.fail(
                        "worker startup timed out: " + (tmp_path / "worker.log").read_text()
                    )
                await asyncio.sleep(0.05)

            deadline = monotonic() + 30
            paused = None
            while monotonic() < deadline:
                assert process.poll() is None, (tmp_path / "worker.log").read_text()
                paused = await engine.get_operation_status(request.context.operation_id)
                progress = paused.extraction_progress if paused is not None else None
                reached = (
                    models.blocked.is_set() and progress and progress["chunk_succeeded"] == 1
                    if kill_at == "successful_chunk"
                    else marker.exists()
                )
                if reached:
                    break
                await asyncio.sleep(0.05)
            else:
                pytest.fail(
                    "worker did not reach its real durable checkpoint: "
                    + (tmp_path / "worker.log").read_text()
                )
            assert paused.status == "running"
            assert not await _visible_chunks(engine, request)
            saved_ids = set(paused.extraction_progress["succeeded_chunk_ids"])
            assert saved_ids
            process.kill()
            # Popen.kill uses TerminateProcess(..., 1) on Windows and SIGKILL on POSIX.
            expected_exit = 1 if os.name == "nt" else -9
            assert await asyncio.to_thread(process.wait, timeout=5) == expected_exit
            models.release.set()
            # An unrelated input completes while A's old lease still exists.
            b = _processing_request(engine)
            b = b.model_copy(
                update={
                    "source": b.source.model_copy(
                        update={"text": b.source.text.replace("Project", "Another project")}
                    )
                }
            )
            completed_b = await engine.process_source(b)
            assert completed_b.status == "succeeded", completed_b.failure_message
            assert await _visible_chunks(engine, b)
            assert not await _visible_chunks(engine, request)
            calls_before_resume = Counter(models.calls)
            first_signature = models.calls[0]
            deadline = monotonic() + 40
            while monotonic() < deadline:
                interrupted = await engine.get_operation_status(request.context.operation_id)
                if interrupted.status == "failed" and interrupted.retryable:
                    break
                await asyncio.sleep(0.1)
            else:
                pytest.fail("killed worker lease did not become recoverable")
            assert saved_ids <= set(interrupted.extraction_progress["succeeded_chunk_ids"])
            resumed = await engine.process_source(request)
            assert resumed.status == "succeeded", resumed.failure_message
            committed = await committed_receipt(engine, resumed)
            assert resumed.attempts == 2
            assert Counter(models.calls)[first_signature] == calls_before_resume[first_signature]
            if kill_at == "extract_prepared":
                assert Counter(models.calls) == calls_before_resume
            assert resumed.result["event_ref"]["event_ids"]
            assert saved_ids <= set(resumed.result["chunk_ref"]["chunk_ids"])
            assert await _visible_chunks(engine, request) == set(
                resumed.result["chunk_ref"]["chunk_ids"]
            )
            assert await engine.process_source(request) == committed
            (tmp_path / "result.json").write_text(
                json.dumps(
                    {
                        "kill_at": kill_at,
                        "backend": config.relational.provider,
                        "saved_chunk_ids": sorted(saved_ids),
                        "a": resumed.model_dump(mode="json"),
                        "b": completed_b.model_dump(mode="json"),
                        "model_calls": len(models.calls),
                    },
                    indent=2,
                )
            )
        finally:
            models.release.set()
            if process.poll() is None:
                process.kill()
            await asyncio.to_thread(process.wait, timeout=5)


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("delete_range", [False, True])
async def test_public_delete_cannot_be_undone_by_late_or_paused_worker(
    processing_env, committed_receipt, paused, delete_range
):
    from time import monotonic

    from aimlab.sag.db import Entity, EventEntity
    from aimlab.sag.pipeline import CancellationToken

    engine, _, models = processing_env
    published_a = _processing_request(engine)
    published_b = _processing_request(engine)
    ready_a = await engine.process_source(published_a)
    ready_b = await engine.process_source(published_b)
    assert ready_a.status == ready_b.status == "succeeded"
    async with engine._session_factory() as session:
        a_entities = set(
            (
                await session.scalars(
                    select(EventEntity.entity_id).where(
                        EventEntity.event_id.in_(ready_a.result["event_ref"]["event_ids"]),
                    )
                )
            ).all()
        )
        b_entities = set(
            (
                await session.scalars(
                    select(EventEntity.entity_id).where(
                        EventEntity.event_id.in_(ready_b.result["event_ref"]["event_ids"]),
                    )
                )
            ).all()
        )
        b_associations = set(
            (
                await session.scalars(
                    select(EventEntity.id).where(
                        EventEntity.event_id.in_(ready_b.result["event_ref"]["event_ids"]),
                    )
                )
            ).all()
        )
        shared_entities = a_entities & b_entities
    assert shared_entities
    candidate = _processing_request(
        engine, source_id=published_a.source.descriptor.source_id, token=2
    )
    token = CancellationToken()
    models.block_at = len(models.calls) + 2
    task = asyncio.create_task(engine.process_source(candidate, cancellation=token))
    try:
        deadline = monotonic() + 10
        while monotonic() < deadline:
            state = await engine.get_operation_status(candidate.context.operation_id)
            if (
                models.blocked.is_set()
                and state
                and state.extraction_progress
                and state.extraction_progress["chunk_succeeded"] == 1
            ):
                break
            assert not task.done(), task.result() if task.done() else None
            await asyncio.sleep(0.03)
        else:
            pytest.fail("candidate did not reach a saved chunk")
        # A's prior complete generation remains available before deletion.
        assert await _visible_chunks(engine, published_a) == set(
            ready_a.result["chunk_ref"]["chunk_ids"]
        )
        if paused:
            token.cancel()
            models.release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
        deletion_id = str(uuid4())
        context = candidate.context.model_copy(
            update={
                "operation_id": deletion_id,
                "idempotency_key": deletion_id,
                "fence_token": 3,
            }
        )
        deleted = (
            await engine.delete_data_source(
                DeleteDataSourceRequest(
                    context=context,
                    data_source_id=candidate.context.fence_scope,
                )
            )
            if delete_range
            else await engine.delete_source(
                DeleteSourceRequest(
                    context=context,
                    data_source_id=candidate.context.fence_scope,
                    source_id=candidate.source.descriptor.source_id,
                )
            )
        )
        assert deleted.status == "succeeded", deleted.failure_message
        committed_delete = await committed_receipt(engine, deleted)
        if not paused:
            token.cancel()
            models.release.set()
            try:
                late = await asyncio.wait_for(task, timeout=5)
                assert late.status == "failed"
            except asyncio.CancelledError:
                pass
        assert not await _visible_chunks(engine, candidate)
        calls = len(models.calls)
        with pytest.raises(StaleFenceError):
            await engine.process_source(candidate)
        assert len(models.calls) == calls
        assert not await _visible_chunks(engine, candidate)
        if delete_range:
            assert not await _visible_chunks(engine, published_b)
        else:
            assert await _visible_chunks(engine, published_b) == set(
                ready_b.result["chunk_ref"]["chunk_ids"]
            )
            async with engine._session_factory() as session:
                assert (
                    set(
                        (
                            await session.scalars(
                                select(Entity.id).where(Entity.id.in_(shared_entities))
                            )
                        ).all()
                    )
                    == shared_entities
                )
                assert (
                    set(
                        (
                            await session.scalars(
                                select(EventEntity.id).where(
                                    EventEntity.event_id.in_(
                                        ready_b.result["event_ref"]["event_ids"]
                                    ),
                                )
                            )
                        ).all()
                    )
                    == b_associations
                )
        replay_delete = (
            await engine.delete_data_source(
                DeleteDataSourceRequest(
                    context=context, data_source_id=candidate.context.fence_scope
                )
            )
            if delete_range
            else await engine.delete_source(
                DeleteSourceRequest(
                    context=context,
                    data_source_id=candidate.context.fence_scope,
                    source_id=candidate.source.descriptor.source_id,
                )
            )
        )
        assert replay_delete == committed_delete
    finally:
        token.cancel()
        models.release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_ordinary_inputs_example_uses_only_public_lifecycle(processing_env):
    import importlib.util
    from pathlib import Path

    engine, config, _ = processing_env
    path = Path(__file__).parents[2] / "examples" / "08_input_isolation.py"
    spec = importlib.util.spec_from_file_location("input_isolation_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    paused, b, a = await module.demonstrate(config, engine._data_source_id)
    assert paused.status == "failed" and paused.retryable
    assert (
        0
        < paused.extraction_progress["chunk_succeeded"]
        < paused.extraction_progress["chunk_total"]
    )
    assert b.status == a.status == "succeeded"
    assert a.attempts == 2


async def test_public_delete_partial_vector_cleanup_is_hidden_and_replayable(
    processing_env, monkeypatch, committed_receipt
):
    from aimlab.sag.exceptions import StorageError

    engine, _, models = processing_env
    a = _processing_request(engine)
    b = _processing_request(engine)
    ready_a = await engine.process_source(a)
    ready_b = await engine.process_source(b)
    assert ready_a.status == ready_b.status == "succeeded"
    deletion_id = str(uuid4())
    context = a.context.model_copy(
        update={
            "operation_id": deletion_id,
            "idempotency_key": deletion_id,
            "fence_token": 2,
        }
    )
    deletion = DeleteSourceRequest(
        context=context,
        data_source_id=a.context.fence_scope,
        source_id=a.source.descriptor.source_id,
    )
    event_collection = engine._repositories.events.INDEX_NAME
    vector = engine._repositories.events.vector_store
    original_delete = vector.delete
    faults = 0

    async def partial_delete(collection, ids):
        nonlocal faults
        if collection == event_collection:
            faults += 1
            await original_delete(collection, ids[:1])
            raise StorageError("injected partial vector deletion", retryable=True)
        return await original_delete(collection, ids)

    monkeypatch.setattr(vector, "delete", partial_delete)
    failed = await engine.delete_source(deletion)
    assert faults > 0
    assert failed.status == "failed" and failed.retryable
    assert not await _visible_chunks(engine, a)
    assert await _visible_chunks(engine, b) == set(ready_b.result["chunk_ref"]["chunk_ids"])
    monkeypatch.setattr(vector, "delete", original_delete)
    calls = len(models.calls)
    deleted = await engine.delete_source(deletion)
    assert deleted.status == "succeeded", deleted.failure_message
    committed = await committed_receipt(engine, deleted)
    assert await engine.delete_source(deletion) == committed
    assert len(models.calls) == calls
    assert not await _visible_chunks(engine, a)
    assert await _visible_chunks(engine, b) == set(ready_b.result["chunk_ref"]["chunk_ids"])
    assert not await vector.get_many(event_collection, ready_a.result["event_ref"]["event_ids"])


@pytest.mark.parametrize("retirement", ["delete", "generation"])
async def test_shared_entity_reuse_survives_retirement(processing_env, monkeypatch, retirement):
    """A stale orphan selection cannot retire B's newly published shared entity."""
    from aimlab.sag.db import Entity, EventEntity

    engine, config, models = processing_env
    a = _processing_request(engine)
    ready_a = await engine.process_source(a)
    assert ready_a.status == "succeeded", ready_a.failure_message
    entities = engine._repositories.entities
    selected_ids = set()
    ready_b = None
    original_response = models.respond
    async with DataEngine(config, data_source_id=engine._data_source_id) as peer:
        b = _processing_request(peer)

        async def publish_peer():
            nonlocal ready_b
            monkeypatch.setattr(models, "respond", original_response)
            ready_b = await peer.process_source(b)
            assert ready_b.status == "succeeded", ready_b.failure_message
            vectors = await entities.vector_store.get_many(entities.INDEX_NAME, tuple(selected_ids))
            assert {record.id for record in vectors} == selected_ids

        if retirement == "delete":
            store = engine._operations()
            original_batch = store.next_delete_batch

            async def select_then_publish(*args, **kwargs):
                batch = await original_batch(*args, **kwargs)
                if batch.entity_ids and ready_b is None:
                    selected_ids.update(batch.entity_ids)
                    # The selection transaction ended; another engine can now reuse E.
                    await publish_peer()
                return batch

            monkeypatch.setattr(store, "next_delete_batch", select_then_publish)
            operation_id = str(uuid4())
            deleted = await engine.delete_source(
                DeleteSourceRequest(
                    context=a.context.model_copy(
                        update={
                            "operation_id": operation_id,
                            "idempotency_key": operation_id,
                            "fence_token": 2,
                        }
                    ),
                    data_source_id=engine._data_source_id,
                    source_id=a.source.descriptor.source_id,
                )
            )
            assert deleted.status == "succeeded", deleted.failure_message
        else:
            async with engine._session_factory() as session:
                selected_ids.update(
                    await session.scalars(
                        select(Entity.id).where(
                            Entity.data_source_id == engine._data_source_id,
                        )
                    )
                )

            def empty_response(path, body):
                response = original_response(path, body)
                if path.endswith("/chat/completions"):
                    import json

                    response["choices"][0]["message"]["content"] = json.dumps(
                        {"type": "response", "data": {"items": []}}
                    )
                return response

            monkeypatch.setattr(models, "respond", empty_response)
            original_delete = engine._delete_vector_groups

            async def delete_after_peer(groups):
                groups = tuple(groups)
                old_events = set(ready_a.result["event_ref"]["event_ids"])
                if ready_b is None and any(
                    repository is engine._repositories.events and old_events.intersection(ids)
                    for repository, ids in groups
                ):
                    await publish_peer()
                await original_delete(groups)

            monkeypatch.setattr(engine, "_delete_vector_groups", delete_after_peer)
            replacement = _processing_request(
                engine, source_id=a.source.descriptor.source_id, token=2
            )
            replaced = await engine.process_source(replacement)
            assert replaced.status == "succeeded", replaced.failure_message
            assert not replaced.result["event_ref"]["event_ids"]
            assert replaced.generation_id != ready_a.generation_id

        assert ready_b is not None and selected_ids
        async with engine._session_factory() as session:
            surviving = set(
                await session.scalars(select(Entity.id).where(Entity.id.in_(selected_ids)))
            )
            referenced = set(
                await session.scalars(
                    select(EventEntity.entity_id).where(
                        EventEntity.event_id.in_(ready_b.result["event_ref"]["event_ids"]),
                        EventEntity.entity_id.in_(selected_ids),
                    )
                )
            )
        assert surviving == referenced == selected_ids
        vectors = await entities.vector_store.get_many(entities.INDEX_NAME, tuple(selected_ids))
        assert {record.id for record in vectors} == selected_ids
        assert await _visible_chunks(peer, b) == set(ready_b.result["chunk_ref"]["chunk_ids"])


@pytest.fixture(params=["sqlite", "postgres"])
async def isolated_engine(tmp_path, request):
    relational = None
    if request.param == "postgres":
        port = os.getenv("SAG_ISOLATION_TEST_PG_PORT")
        if not port:
            pytest.skip("disposable PostgreSQL endpoint not explicitly configured")
        relational = RelationalConfig(
            provider="postgres",
            host="127.0.0.1",
            port=int(port),
            user="sag_isolation",
            password="local-test-only",
            database="sag_isolation",
            # Real-lease qualification must observe the lease outcome rather
            # than the driver's default 30-second command timeout.
            command_timeout=90,
        )
    config = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "sag"),
        relational=relational,
        llm=LLMConfig(api_key="local", model="local"),
        embedding=EmbeddingConfig(model="local", schema_dimensions=32),
    )
    engine = DataEngine(config, data_source_id=str(uuid4()))
    if request.param == "postgres":
        await engine.init_schema()
    async with engine:
        await engine._ensure_source()
        yield engine


def _request(engine):
    operation_id = str(uuid4())
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id=operation_id,
            idempotency_key=operation_id,
            request_digest="a" * 64,
            fence_scope=engine._data_source_id,
            fence_token=1,
            owner_id="worker",
            lease_seconds=120,
            isolation="input",
        ),
        source=TextSource(
            text="one ordinary input",
            descriptor=SourceDescriptor(
                data_source_id=engine._data_source_id, source_id=str(uuid4()), source_type="article"
            ),
        ),
    )


def _event(request, generation_id=None):
    return SourceEvent(
        id=str(uuid4()),
        data_source_id=request.context.fence_scope,
        source_type="ARTICLE",
        source_id=request.source.descriptor.source_id,
        generation_id=generation_id,
        title="Committed result",
        summary="",
        content="A relation transaction must precede deletion admission or be rejected",
    )


async def test_vector_guard_renews_lease_from_write_completion_time(isolated_engine):
    """PostgreSQL 的事务起始时间不能充当持锁向量写入结束后的续租时间。"""
    from datetime import timedelta

    from aimlab.sag.db import SAGOperation
    from aimlab.sag.db.clock import database_utcnow

    engine = isolated_engine
    request = _request(engine)
    store = engine._operations()
    await store.begin_process(request)
    execution = await store.claim(request)
    assert execution is not None

    async with store.guard_vector_write(request, execution_attempt=execution.state.attempts):
        # 此事务在 guard 取得锁后才开始；无需等待整个 lease 或伪造数据库时钟。
        async with engine._session_factory() as observer:
            write_completed_at = await database_utcnow(observer)

    async with engine._session_factory() as session:
        operation = await session.get(SAGOperation, request.context.operation_id)
        assert operation is not None
        assert operation.heartbeat_at >= write_completed_at
        assert operation.lease_expires_at >= write_completed_at + timedelta(
            seconds=request.context.lease_seconds
        )


async def test_vector_write_does_not_block_other_input_heartbeat(isolated_engine):
    """A 的物理向量写入仍在进行时，B 必须能独立续租。"""
    engine = isolated_engine
    store = engine._operations()
    a, b = _request(engine), _request(engine)
    assert a.source.descriptor.source_id != b.source.descriptor.source_id
    await store.begin_process(a)
    await store.begin_process(b)
    a_execution = await store.claim(a)
    b_execution = await store.claim(b)
    assert a_execution is not None and b_execution is not None
    entered, release = asyncio.Event(), asyncio.Event()

    async def write_a():
        async with store.guard_vector_write(a, execution_attempt=a_execution.state.attempts):
            entered.set()
            await release.wait()

    a_task = asyncio.create_task(write_a())
    b_task = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        b_task = asyncio.create_task(
            store.heartbeat(b, execution_attempt=b_execution.state.attempts)
        )
        heartbeat = await asyncio.wait_for(asyncio.shield(b_task), timeout=2)
        assert not release.is_set()
        assert heartbeat.status == "running"
        assert heartbeat.attempts == b_execution.state.attempts == 1
    finally:
        # Release the physical writer before collecting the heartbeat; cancelling
        # a waiting heartbeat while the write gate is held can mask the failure.
        release.set()
        tasks = [a_task, *([b_task] if b_task is not None else [])]
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=10)


async def test_waiting_heartbeat_cannot_shorten_its_vector_write_lease(
    isolated_engine, monkeypatch
):
    """自己的心跳等待向量写入后，不能用等待前时间覆盖结束时续租。"""
    from datetime import timedelta

    from sqlalchemy import func

    import aimlab.sag._operation_store as operation_store_module
    from aimlab.sag.db import SAGOperation

    engine = isolated_engine
    if engine._config.relational.provider != "postgres":
        pytest.skip("PostgreSQL operation row-lock waiting regression")
    request = _request(engine)
    request = request.model_copy(
        update={"context": request.context.model_copy(update={"lease_seconds": 30})}
    )
    store = engine._operations()
    await store.begin_process(request)
    execution = await store.claim(request)
    assert execution is not None
    elapsed = timedelta()
    original_clock = operation_store_module.database_utcnow

    async def advanced_clock(session):
        return await original_clock(session) + elapsed

    monkeypatch.setattr(operation_store_module, "database_utcnow", advanced_clock)
    entered, release = asyncio.Event(), asyncio.Event()
    completed_at = []
    heartbeat_pid = []
    heartbeat = None
    original_session_factory = store._session_factory

    @asynccontextmanager
    async def observed_session_factory():
        async with original_session_factory() as session:
            if asyncio.current_task() is heartbeat:
                heartbeat_pid.append(await session.scalar(select(func.pg_backend_pid())))
            yield session

    monkeypatch.setattr(store, "_session_factory", observed_session_factory)

    async def write():
        async with store.guard_vector_write(request, execution_attempt=execution.state.attempts):
            entered.set()
            await release.wait()
            async with engine._session_factory() as observer:
                completed_at.append(await advanced_clock(observer))

    writing = asyncio.create_task(write())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        elapsed = timedelta(seconds=10)
        heartbeat = asyncio.create_task(
            store.heartbeat(request, execution_attempt=execution.state.attempts)
        )
        # Wait for an actual PostgreSQL lock waiter, rather than guessing where
        # the heartbeat reached with a sleep or implementation-specific hook.
        async with asyncio.timeout(5), engine._session_factory() as observer:
            while not heartbeat_pid or not await observer.scalar(
                select(func.pg_blocking_pids(heartbeat_pid[0]))
            ):
                await asyncio.sleep(0.01)
        assert not heartbeat.done()
        elapsed = timedelta(seconds=41)
        release.set()
        await asyncio.wait_for(writing, timeout=5)
        state = await asyncio.wait_for(heartbeat, timeout=5)
        assert state.status == "running" and state.attempts == 1
        async with engine._session_factory() as observer:
            operation = await observer.get(SAGOperation, request.context.operation_id)
            assert operation is not None
            assert operation.heartbeat_at >= completed_at[0]
            assert operation.lease_expires_at >= completed_at[0] + timedelta(seconds=30)
    finally:
        release.set()
        tasks = [writing, *([heartbeat] if heartbeat is not None else [])]
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=10)


@pytest.mark.skipif(
    os.getenv("SAG_ISOLATION_TEST_REAL_LEASE") != "1",
    reason="set SAG_ISOLATION_TEST_REAL_LEASE=1 for real 30-second lease qualification",
)
async def test_slow_vector_write_preserves_other_input_real_lease(isolated_engine):
    """真实时间慢写超过 30 秒时，B 续租后仍能保存 checkpoint。"""
    from time import monotonic

    from aimlab.sag.db import SAGOperation
    from aimlab.sag.db.clock import database_utcnow
    from aimlab.sag.operations import OperationCheckpoint

    engine = isolated_engine
    store = engine._operations()
    a, b = (
        request.model_copy(
            update={"context": request.context.model_copy(update={"lease_seconds": 30})}
        )
        for request in (_request(engine), _request(engine))
    )
    await store.begin_process(a)
    await store.begin_process(b)
    a_execution = await store.claim(a)
    b_execution = await store.claim(b)
    assert a_execution is not None and b_execution is not None
    entered, release = asyncio.Event(), asyncio.Event()

    async def write_a():
        async with store.guard_vector_write(a, execution_attempt=a_execution.state.attempts):
            entered.set()
            await release.wait()

    async with engine._session_factory() as observer:
        database_started_at = await database_utcnow(observer)
    a_task = asyncio.create_task(write_a())
    heartbeats = []
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        started = monotonic()
        while True:
            heartbeat_task = asyncio.create_task(
                store.heartbeat(b, execution_attempt=b_execution.state.attempts)
            )
            heartbeats.append(heartbeat_task)
            # Qualification spans real wall-clock time under host load. Keep
            # this bound below the 30-second lease; the fast regression uses 2s.
            heartbeat = await asyncio.wait_for(asyncio.shield(heartbeat_task), timeout=5)
            assert heartbeat.status == "running" and heartbeat.attempts == 1
            elapsed = monotonic() - started
            if elapsed >= 31:
                break
            await asyncio.sleep(min(5, 31 - elapsed))
        assert not release.is_set()
        assert len(heartbeats) >= 6
        release.set()
        await asyncio.wait_for(a_task, timeout=5)
        saved = await store.checkpoint(
            b,
            OperationCheckpoint.PARSED,
            {"qualification": "other input kept its lease"},
            execution_attempt=b_execution.state.attempts,
        )
        assert saved.checkpoint == "parsed" and saved.attempts == 1
        async with engine._session_factory() as observer:
            now = await database_utcnow(observer)
            operation = await observer.get(SAGOperation, b.context.operation_id)
            assert operation is not None and operation.lease_expires_at > now
            assert (now - database_started_at).total_seconds() >= 30
    finally:
        release.set()
        await asyncio.wait_for(
            asyncio.gather(a_task, *heartbeats, return_exceptions=True), timeout=10
        )


async def test_input_operation_has_one_owner_across_two_engines(isolated_engine):
    """两个独立 engine 争抢同一 input operation，只能有一个执行 owner。"""
    engine = isolated_engine
    request = _request(engine)
    other = request.model_copy(
        update={"context": request.context.model_copy(update={"owner_id": "other-worker"})}
    )
    store = engine._operations()
    await store.begin_process(request)
    async with DataEngine(engine._config, data_source_id=engine._data_source_id) as peer:
        peer_store = peer._operations()
        claims = await asyncio.gather(store.claim(request), peer_store.claim(other))
        assert sum(claim is not None for claim in claims) == 1
        winner = next(claim for claim in claims if claim is not None)
        assert winner.state.attempts == 1
        assert winner.owner_id in {request.context.owner_id, other.context.owner_id}
        assert await store.claim(request) is None
        assert await peer_store.claim(other) is None
        current = await peer_store.execution(request.context.operation_id)
        assert current is not None
        assert current.state.attempts == 1 and current.owner_id == winner.owner_id


@pytest.mark.parametrize("delete_range", [False, True], ids=["input", "range"])
async def test_delete_waits_for_physical_vector_write_and_removes_it(
    processing_env, monkeypatch, delete_range
):
    """独立续租不放松删除屏障，已进入存储的旧写入仍先结束再清除。"""
    from aimlab.sag.core.adapters.models import Filter, VectorQuery

    engine, _, _ = processing_env
    request = _processing_request(engine)
    repository = engine._repositories.source_chunks
    vector = repository.vector_store.inner
    original_upsert = vector.upsert
    entered, release, deleting = asyncio.Event(), asyncio.Event(), asyncio.Event()
    completed_writes = 0

    async def paused_upsert(collection, records):
        nonlocal completed_writes
        entered.set()
        await release.wait()
        result = await original_upsert(collection, records)
        completed_writes += 1
        return result

    monkeypatch.setattr(vector, "upsert", paused_upsert)
    operation_id = str(uuid4())
    context = request.context.model_copy(
        update={"operation_id": operation_id, "idempotency_key": operation_id, "fence_token": 2}
    )

    async def delete():
        deleting.set()
        if delete_range:
            return await engine.delete_data_source(
                DeleteDataSourceRequest(context=context, data_source_id=engine._data_source_id)
            )
        return await engine.delete_source(
            DeleteSourceRequest(
                context=context,
                data_source_id=engine._data_source_id,
                source_id=request.source.descriptor.source_id,
            )
        )

    write_task = asyncio.create_task(engine.process_source(request))
    delete_task = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=10)
        delete_task = asyncio.create_task(delete())
        await asyncio.wait_for(deleting.wait(), timeout=5)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(delete_task), timeout=0.2)
        release.set()
        deleted = await asyncio.wait_for(delete_task, timeout=10)
        assert deleted.status == "succeeded", deleted.failure_message
        await asyncio.wait_for(write_task, timeout=10)
        assert completed_writes >= 1
        remaining = await repository.vector_store.query(
            repository.INDEX_NAME,
            VectorQuery(filters=Filter.eq("source_id", request.source.descriptor.source_id)),
        )
        assert remaining == []
    finally:
        release.set()
        tasks = [write_task, *([delete_task] if delete_task is not None else [])]
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=15)


@pytest.mark.parametrize("delete_range", [False, True])
async def test_relation_transaction_orders_before_concurrent_delete(isolated_engine, delete_range):
    engine = isolated_engine
    request = _request(engine)
    store = engine._operations()
    await store.begin_process(request)
    execution = await store.claim(request)
    assert execution is not None
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def guard(session):
        nonlocal calls
        await store.guard_execution(session, request, execution_attempt=execution.state.attempts)
        calls += 1
        if calls == 1:
            entered.set()
            await release.wait()

    saver = EventSaver(
        session_factory=engine._session_factory,
        repositories=engine._repositories,
        embedding=object(),
    )
    event = _event(request, execution.state.generation_id)
    event.chunk_id = str(uuid4())
    config = ExtractConfig(
        storage_mode=engine._config.storage_mode,
        write_plan=ExtractionWritePlan.from_storage_mode(engine._config.storage_mode),
        data_source_id=request.context.fence_scope,
        source_type="ARTICLE",
        source_id=request.source.descriptor.source_id,
        source_version="v1",
        generation_id=execution.state.generation_id,
        chunk_ids=(event.chunk_id,),
    )
    async with engine._session_factory() as session:
        session.add(
            SourceChunk(
                id=event.chunk_id,
                data_source_id=config.data_source_id,
                source_type=config.source_type,
                source_id=config.source_id,
                generation_id=config.generation_id,
                content=request.source.text,
            )
        )
        await session.commit()
    writing = asyncio.create_task(saver._save_to_database([event], config, operation_guard=guard))
    await asyncio.wait_for(entered.wait(), timeout=5)
    context = request.context.model_copy(
        update={"operation_id": str(uuid4()), "idempotency_key": str(uuid4()), "fence_token": 2}
    )
    delete = (
        DeleteDataSourceRequest(context=context, data_source_id=request.context.fence_scope)
        if delete_range
        else DeleteSourceRequest(
            context=context,
            data_source_id=request.context.fence_scope,
            source_id=request.source.descriptor.source_id,
        )
    )
    delete_entered = asyncio.Event()

    async def admit_delete():
        delete_entered.set()
        if delete_range:
            return await store.begin_delete_data_source(delete)
        return await store.begin_delete_source(delete)

    deleting = asyncio.create_task(admit_delete())
    try:
        await delete_entered.wait()
        await asyncio.sleep(0.05)
        assert not deleting.done(), "deletion cannot cross the relation transaction's guard"
        release.set()
        saved, deletion = await asyncio.wait_for(asyncio.gather(writing, deleting), timeout=5)
        assert saved.event_ids == [event.id]
        assert deletion.status == "accepted"
        with pytest.raises(StaleFenceError):
            await saver._save_to_database(
                [_event(request, execution.state.generation_id)], config, operation_guard=guard
            )
        async with engine._session_factory() as session:
            assert (
                await session.scalars(
                    select(SourceEvent.id).where(
                        SourceEvent.data_source_id == request.context.fence_scope
                    )
                )
            ).all() == [event.id]
    finally:
        release.set()
        for task in (writing, deleting):
            if not task.done():
                task.cancel()
        await asyncio.gather(writing, deleting, return_exceptions=True)


async def test_first_adoption_waits_for_legacy_relation_transaction(isolated_engine):
    engine = isolated_engine
    request = _request(engine)
    store = engine._operations()
    adopting = None
    try:
        async with engine._session_factory() as session:
            await store.guard_stage_write(session)
            session.add(_event(request))
            adopting = asyncio.create_task(store.begin_process(request))
            await asyncio.sleep(0.05)
            assert not adopting.done(), (
                "first adoption must serialize with an existing stage writer"
            )
            await session.commit()
        accepted = await asyncio.wait_for(adopting, timeout=5)
        assert accepted.status == "accepted"
    finally:
        if adopting is not None and not adopting.done():
            adopting.cancel()
            await asyncio.gather(adopting, return_exceptions=True)


async def test_range_relation_delete_cannot_deadlock_new_admission(isolated_engine, monkeypatch):
    from aimlab.sag.exceptions import ResourceBusyError

    engine = isolated_engine
    if engine._config.relational.provider != "postgres":
        pytest.skip("PostgreSQL row-lock ordering regression")
    request = _request(engine)
    store = engine._operations()
    await store.begin_process(request)
    context = request.context.model_copy(
        update={"operation_id": str(uuid4()), "idempotency_key": str(uuid4()), "fence_token": 2}
    )
    deletion = DeleteDataSourceRequest(context=context, data_source_id=request.context.fence_scope)
    await store.begin_delete_data_source(deletion)
    execution = await store.claim(deletion)
    assert execution is not None
    kwargs = {"execution_attempt": execution.state.attempts}
    await store.prepare_delete(deletion, **kwargs)
    assert (await store.next_delete_batch(deletion, **kwargs)).empty
    await store.mark_delete_vectors_complete(deletion, **kwargs)
    guarded = asyncio.Event()
    release = asyncio.Event()
    admission_entered = asyncio.Event()
    original_guard = store._guard_delete_execution
    original_begin = store.begin_process

    async def guard_then_wait(*args):
        await original_guard(*args)
        guarded.set()
        await release.wait()

    async def track_admission(*args, **kwargs):
        if asyncio.current_task().get_name() == "admit-new":
            admission_entered.set()
        return await original_begin(*args, **kwargs)

    monkeypatch.setattr(store, "_guard_delete_execution", guard_then_wait)
    # An active range delete may reject admission in the read-only preflight,
    # before any mutation lock. Observe the attempt, not a particular lock seam.
    monkeypatch.setattr(store, "begin_process", track_admission)
    deleting = asyncio.create_task(store.delete_relations(deletion, **kwargs))
    await asyncio.wait_for(guarded.wait(), timeout=5)
    adopting = asyncio.create_task(store.begin_process(_request(engine)), name="admit-new")
    try:
        await asyncio.wait_for(admission_entered.wait(), timeout=5)
        await asyncio.sleep(0.05)
        release.set()
        deleted = await asyncio.wait_for(deleting, timeout=5)
        assert deleted.checkpoint == "relations_deleted"
        with pytest.raises(ResourceBusyError):
            await asyncio.wait_for(adopting, timeout=5)
    finally:
        release.set()
        for task in (deleting, adopting):
            if not task.done():
                task.cancel()
        await asyncio.gather(deleting, adopting, return_exceptions=True)


@pytest.mark.parametrize("isolation", [None, "input"])
async def test_delete_replay_orders_before_reprovisioning(isolated_engine, isolation):
    """A missing owner row cannot let a new writer race a retired range's repair."""
    engine = isolated_engine
    context = _request(engine).context.model_copy(update={"isolation": isolation})
    deletion = DeleteDataSourceRequest(context=context, data_source_id=context.fence_scope)
    assert (await engine.delete_data_source(deletion)).status == "succeeded"

    sweeping, resume, attempted = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def pause_sweep(kinds, receipt):
        if receipt is None:
            sweeping.set()
            await resume.wait()

    async def adopt():
        attempted.set()
        return await engine.ensure_data_source("replacement")

    replay = asyncio.create_task(
        engine.delete_data_source(deletion, on_vector_progress=pause_sweep)
    )
    await asyncio.wait_for(sweeping.wait(), timeout=5)
    writer = asyncio.create_task(adopt())
    try:
        await asyncio.wait_for(attempted.wait(), timeout=5)
        done, _ = await asyncio.wait({writer}, timeout=0.2)
        assert not done
    finally:
        resume.set()
        await asyncio.wait_for(asyncio.gather(replay, writer), timeout=10)
    assert replay.result().status == "succeeded"
    assert writer.result() == context.fence_scope
    assert (await engine._operations().begin_process(_request(engine))).status == "accepted"


async def test_default_range_delete_orders_before_expired_lease_admission(
    isolated_engine, monkeypatch
):
    """默认删除租约中途到期时，新请求不能反向持有 range/ledger 锁。"""
    from datetime import timedelta

    from sqlalchemy import func

    import aimlab.sag._operation_store as operation_store_module
    from aimlab.sag.exceptions import ResourceBusyError

    engine = isolated_engine
    if engine._config.relational.provider != "postgres":
        pytest.skip("PostgreSQL row-lock ordering regression")
    request = _request(engine)
    context = request.context.model_copy(update={"isolation": None, "lease_seconds": 30})
    deletion = DeleteDataSourceRequest(context=context, data_source_id=context.fence_scope)
    admission = _request(engine)
    admission = admission.model_copy(
        update={
            "context": admission.context.model_copy(update={"isolation": None, "fence_token": 2})
        }
    )
    store = engine._operations()
    await store.begin_delete_data_source(deletion)
    claim = await store.claim(deletion)
    assert claim is not None
    kwargs = {"execution_attempt": claim.state.attempts}
    await store.prepare_delete(deletion, **kwargs)
    assert (await store.next_delete_batch(deletion, **kwargs)).empty
    await store.mark_delete_vectors_complete(deletion, **kwargs)

    elapsed = timedelta()
    original_clock = operation_store_module.database_utcnow
    original_guard = store._guard_delete_execution
    original_accept = store._accept_fence
    guarded = asyncio.Event()
    release = asyncio.Event()
    admission_entered = asyncio.Event()
    backend_pids = {}

    async def advanced_clock(session):
        return await original_clock(session) + elapsed

    async def guard_then_wait(session, *args):
        await original_guard(session, *args)
        backend_pids["delete"] = await session.scalar(select(func.pg_backend_pid()))
        guarded.set()
        await release.wait()

    async def observe_admission(session, *args):
        backend_pids["admission"] = await session.scalar(select(func.pg_backend_pid()))
        admission_entered.set()
        await original_accept(session, *args)

    monkeypatch.setattr(operation_store_module, "database_utcnow", advanced_clock)
    monkeypatch.setattr(store, "_guard_delete_execution", guard_then_wait)
    monkeypatch.setattr(store, "_accept_fence", observe_admission)
    deleting = asyncio.create_task(store.delete_relations(deletion, **kwargs))
    admitting = None
    try:
        await asyncio.wait_for(guarded.wait(), timeout=5)
        # 删除已通过租约校验；模拟其关系清理持续到租约到期，不实际等 30 秒。
        elapsed = timedelta(seconds=context.lease_seconds + 1)
        admitting = asyncio.create_task(store.begin_process(admission))
        await asyncio.wait_for(admission_entered.wait(), timeout=5)
        # 等待真实锁竞争，而不是用固定 sleep 猜测事务执行到了哪个位置。
        async with asyncio.timeout(5), engine._session_factory() as observer:
            while backend_pids["delete"] not in await observer.scalar(
                select(func.pg_blocking_pids(backend_pids["admission"]))
            ):
                await asyncio.sleep(0.01)
        release.set()
        deleted, rejected = await asyncio.wait_for(
            asyncio.gather(deleting, admitting, return_exceptions=True), timeout=5
        )
        assert not isinstance(deleted, BaseException), deleted
        assert deleted.checkpoint == "relations_deleted"
        # 删除提交时已续租，新请求随后检查到有效租约，应正常拒绝而非死锁。
        assert isinstance(rejected, ResourceBusyError), rejected
        assert (await store.complete_delete(deletion, **kwargs)).status == "succeeded"
    finally:
        release.set()
        tasks = [deleting, *([admitting] if admitting is not None else [])]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
