"""Real model/embedding calls interrupted after a durable Chunk checkpoint.

Only observation hooks are installed: model responses and storage writes remain real.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import traceback
from contextvars import ContextVar

import httpx
import pytest
from sqlalchemy import select

from aimlab.sag import DataEngine
from aimlab.sag.config import EngineConfig
from aimlab.sag.db import SourceEvent
from aimlab.sag.operations import OperationContext, ProcessSourceRequest
from aimlab.sag.pipeline import (
    CancellationToken,
    ChunkOptions,
    ExtractionOptions,
    RelatedEventContextOptions,
    SourceDescriptor,
    TextSource,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("cancel_mode", ["token", "task"])
async def test_live_chunk_checkpoint_resume(
    llm_config, embedding_config, tmp_path, monkeypatch, cancel_mode
):
    config = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "data"),
        llm=llm_config.model_copy(update={"timeout": 60, "max_retries": 0, "max_tokens": 4096}),
        embedding=embedding_config,
    )
    text = "\n\n".join(
        f"# Project {name}\n\n"
        f"On September {day}, 2026, engineer Alice Chen and manager Bob Wang reviewed "
        f"the {name} project at Acme Corporation. Alice completed the database migration "
        f"and verified all 120 test records. Bob approved the release for September {day + 1}. "
        f"The team agreed to monitor request latency for 48 hours after release."
        for name, day in [("Atlas", 1), ("Beacon", 3), ("Cedar", 5)]
    )
    request = ProcessSourceRequest(
        context=OperationContext(
            operation_id="live-resume",
            idempotency_key="live-resume",
            request_digest=hashlib.sha256(text.encode()).hexdigest(),
            fence_scope="live-resume-ds",
            fence_token=1,
            owner_id="worker",
        ),
        source=TextSource(
            text=text,
            descriptor=SourceDescriptor(
                data_source_id="live-resume-ds", source_id="sample", source_type="text"
            ),
        ),
        chunk_options=ChunkOptions(strategy="heading_strict"),
        extraction_options=ExtractionOptions(
            contract="minimal",
            max_retries=1,
            enable_parent_summary=True,
            related_events=RelatedEventContextOptions(enabled=False),
            execution={"max_concurrency": 1},
        ),
    )
    current_chunk = ContextVar("live_resume_chunk", default=None)
    phase = "before_cancel"
    calls = []
    http_calls = []
    saved_ids = set()
    sent_after_checkpoint = asyncio.Event()
    original_transport = httpx.AsyncHTTPTransport.handle_async_request

    async def transport(self, req):
        if not req.url.path.endswith("/chat/completions"):
            return await original_transport(self, req)
        record = {
            "phase": phase,
            "chunk_id": current_chunk.get(),
            "body_sent": False,
            "transport_cancelled": False,
        }
        http_calls.append(record)
        original_trace = req.extensions.get("trace")

        async def trace(name, info):
            if original_trace is not None:
                await original_trace(name, info)
            if name.endswith("send_request_body.complete"):
                record["body_sent"] = True
                if phase == "before_cancel" and saved_ids and current_chunk.get():
                    sent_after_checkpoint.set()

        req.extensions["trace"] = trace
        try:
            response = await original_transport(self, req)
            record["status_code"] = response.status_code
            return response
        except asyncio.CancelledError:
            record["transport_cancelled"] = True
            raise

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport)
    payload_sizes = []

    def measure_payload(work, result=None):
        # SQLAlchemy's default JSON serializer; measure UTF-8 bytes, not SQLite pages.
        def size(value):
            return len(json.dumps(value).encode("utf-8"))

        def without_progress(value):
            if isinstance(value, dict):
                return {
                    key: without_progress(item)
                    for key, item in value.items()
                    if key not in {"extraction_progress", "chunk_reused"}
                }
            if isinstance(value, list):
                return [without_progress(item) for item in value]
            return value

        progress = (work or {}).get("extraction_progress", {})
        return {
            "work_bytes": size(work),
            "work_added_progress_bytes": size(work) - size(without_progress(work)),
            "progress_bytes": size(progress),
            "chunk_record_bytes": [size(row) for row in progress.get("chunks", {}).values()],
            "result_bytes": size(result),
            "result_added_progress_bytes": size(result) - size(without_progress(result)),
        }

    def observe_chunks(engine):
        original_advance = engine._advance_process_operation

        async def advance(*args, **kwargs):
            try:
                advanced = await original_advance(*args, **kwargs)
                snapshot = await engine._operations().execution(request.context.operation_id)
                payload_sizes.append(
                    {
                        "checkpoint": str(snapshot.state.checkpoint),
                        **measure_payload(snapshot.work_payload, snapshot.state.result),
                    }
                )
                return advanced
            except Exception:
                traceback.print_exc()
                raise

        monkeypatch.setattr(engine, "_advance_process_operation", advance)
        extractor = engine._extract_adapter.extractor
        original_extract = extractor.extract_from_chunk

        async def extract(chunk, options):
            calls.append({"phase": phase, "chunk_id": chunk.id, "rank": chunk.rank})
            marker = current_chunk.set(chunk.id)
            try:
                return await original_extract(chunk, options)
            finally:
                current_chunk.reset(marker)

        monkeypatch.setattr(extractor, "extract_from_chunk", extract)

    report = {"model": llm_config.model, "cancel_mode": cancel_mode}
    async with DataEngine(config, data_source_id="live-resume-ds") as engine:
        observe_chunks(engine)
        store = engine._operations()
        original_save = store.save_chunk_checkpoint

        async def save(*args, **kwargs):
            result = await original_save(*args, **kwargs)
            if kwargs.get("chunk_id") is not None:
                saved_ids.add(kwargs["chunk_id"])
            return result

        monkeypatch.setattr(store, "save_chunk_checkpoint", save)
        token = CancellationToken()
        task = asyncio.create_task(engine.process_source(request, cancellation=token))
        sent_waiter = asyncio.create_task(sent_after_checkpoint.wait())
        try:
            done, _ = await asyncio.wait(
                {task, sent_waiter}, timeout=180, return_when=asyncio.FIRST_COMPLETED
            )
            if task in done:
                pytest.fail(f"Operation ended before interruption: {await task}")
            assert sent_waiter in done, "Timed out before second real Chunk HTTP request"
            assert not task.done(), "Model completed before a real in-flight interruption"
            started = time.monotonic()
            if cancel_mode == "token":
                token.cancel()
            else:
                task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=15)
            report["cancel_latency_seconds"] = round(time.monotonic() - started, 4)
        finally:
            sent_waiter.cancel()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, sent_waiter, return_exceptions=True)

        paused = await engine.get_operation_status(request.context.operation_id)
        assert paused.status == "failed" and paused.retryable, paused
        assert paused.failure_code == "cancelled"
        progress = paused.extraction_progress
        assert progress["chunk_total"] == 3
        assert progress["chunk_succeeded"] == 1
        assert progress["chunk_pending"] == 2
        assert progress["chunk_failed"] == 0
        assert set(progress["succeeded_chunk_ids"]) == saved_ids
        assert any(item["body_sent"] and item["transport_cancelled"] for item in http_calls)
        execution = await store.execution(request.context.operation_id)
        original_ids = execution.work_payload["chunk_ref"]["chunk_ids"]
        cached = execution.work_payload["extraction_progress"]["chunks"]
        cached_events = [event for row in cached.values() for event in row["events"]]
        assert cached_events, "First real response must contain events for reuse validation"
        async with engine._session_factory() as session:
            assert not (await session.scalars(select(SourceEvent))).all()
        report["paused_progress"] = progress
        report["paused_payload_bytes"] = measure_payload(execution.work_payload)
        report["events_uncommitted_at_pause"] = True
        print("LIVE_PAUSED " + json.dumps(report, ensure_ascii=False), flush=True)

    phase = "resume"
    async with DataEngine(config, data_source_id="live-resume-ds") as engine:
        observe_chunks(engine)
        completed = await asyncio.wait_for(
            engine.process_source(request, cancellation=CancellationToken()), timeout=240
        )
        assert completed.status == "succeeded", completed
        assert completed.attempts == 2
        assert completed.result["chunk_ref"]["chunk_ids"] == original_ids
        resumed_ids = {item["chunk_id"] for item in calls if item["phase"] == "resume"}
        assert resumed_ids == set(original_ids) - saved_ids
        assert not saved_ids.intersection(
            item["chunk_id"] for item in http_calls if item["phase"] == "resume"
        )
        event_ref = completed.result["event_ref"]
        assert event_ref["stats"]["chunk_reused"] == 1
        assert event_ref["parent_event_ids"]
        event_ids = event_ref["event_ids"]
        assert len(event_ids) == len(set(event_ids))
        async with engine._session_factory() as session:
            events = (await session.scalars(select(SourceEvent))).all()
            assert {event.id for event in events} == set(event_ids)
        # The existing saver remaps temporary event IDs to generation-stable IDs.
        # Verify the cached content survives that normal commit transformation.
        preserved_fields = ("chunk_id", "title", "content", "references", "keywords")
        actual = [
            {key: getattr(event, key) for key in preserved_fields}
            for event in events
            if event.chunk_id in saved_ids
        ]
        expected = [{key: event[key] for key in preserved_fields} for event in cached_events]
        assert sorted(actual, key=lambda row: json.dumps(row, sort_keys=True)) == sorted(
            expected, key=lambda row: json.dumps(row, sort_keys=True)
        )
        parents = {event.id: event.parent_id for event in events}
        for event in events:
            ancestor = event.id
            seen = set()
            while parents[ancestor] is not None:
                assert ancestor not in seen, "Cycle in final parent links"
                seen.add(ancestor)
                ancestor = parents[ancestor]
                assert ancestor in parents, "Dangling final parent link"
            assert ancestor in event_ref["parent_event_ids"]
        progress = completed.extraction_progress
        assert progress["chunk_succeeded"] == 3
        assert progress["chunk_failed"] == progress["chunk_pending"] == 0
        assert progress["token_usage"]["total_tokens"] > 0
        assert progress["token_usage"]["complete"] is False
        before_calls = len(http_calls)
        replay = await engine.process_source(request)
        assert replay.result == completed.result
        assert replay.extraction_progress == completed.extraction_progress
        assert len(http_calls) == before_calls
        report.update(
            completed_progress=progress,
            final_event_count=len(events),
            parent_event_count=len(event_ref["parent_event_ids"]),
            cached_event_content_preserved=True,
            chunk_ids_unchanged=True,
            completed_replay_model_calls=0,
            chunk_calls=calls,
            http_calls=http_calls,
            payload_sizes=payload_sizes,
        )
    path = tmp_path / "result.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("LIVE_RESULT " + str(path), flush=True)
