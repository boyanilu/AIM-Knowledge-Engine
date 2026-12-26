"""Live LLM/embedding cancellation with isolated SQLite and LanceDB storage."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from aimlab.sag import DataEngine
from aimlab.sag.config import EngineConfig
from aimlab.sag.pipeline import (
    CancellationToken,
    ChunkOptions,
    ExtractionExecutionOptions,
    ExtractionOptions,
    PipelineCancelledError,
    RelatedEventContextOptions,
    SourceDescriptor,
    TextSource,
)

pytestmark = pytest.mark.integration


async def test_live_extraction_cancel_and_restart(
    llm_config, embedding_config, tmp_path, monkeypatch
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
        f"The team agreed to monitor request latency for 48 hours after release. "
        f"Alice owns the monitoring report and Bob will review the results at the next meeting."
        for name, day in [("Atlas", 1), ("Beacon", 3), ("Cedar", 5)]
    )
    descriptor = SourceDescriptor(
        data_source_id="live-cancel-test", source_type="text", source_id="sample"
    )
    options = ExtractionOptions(
        contract="minimal",
        max_retries=1,
        related_events=RelatedEventContextOptions(enabled=False),
        execution=ExtractionExecutionOptions(max_concurrency=2),
    )
    report = {"model": llm_config.model, "storage": "isolated SQLite + LanceDB"}
    async with DataEngine(config) as engine:
        ref = await engine.ingest(
            TextSource(text=text, descriptor=descriptor),
            chunk_options=ChunkOptions(strategy="heading_strict"),
        )
        assert len(ref.chunk_ids) == 3
        report["chunks"] = len(ref.chunk_ids)
        baseline = await asyncio.wait_for(engine.extract(ref, options), timeout=180)
        assert baseline.event_count > 0
        before = [item.model_dump(mode="json") for item in await engine.load_events(baseline)]
        report["baseline_event_count"] = baseline.event_count
        report["baseline_titles"] = [item.get("title") for item in before]
        print("LIVE_BASELINE " + json.dumps(report, ensure_ascii=False), flush=True)

        # Instrument real HTTP transport; do not replace its network call or response.
        sent = asyncio.Event()
        requests = []
        original_transport = httpx.AsyncHTTPTransport.handle_async_request

        async def transport(self, request):
            if not request.url.path.endswith("/chat/completions"):
                return await original_transport(self, request)
            record = {"body_sent": False, "transport_cancelled": False}
            requests.append(record)
            original_trace = request.extensions.get("trace")

            async def trace(name, info):
                if original_trace is not None:
                    await original_trace(name, info)
                if name.endswith("send_request_body.complete"):
                    record["body_sent"] = True
                    if sum(item["body_sent"] for item in requests) >= 2:
                        sent.set()

            request.extensions["trace"] = trace
            try:
                response = await original_transport(self, request)
                record["status_code"] = response.status_code
                return response
            except asyncio.CancelledError:
                record["transport_cancelled"] = True
                raise

        save_calls = 0
        original_save = engine._extractor._save_events

        async def save(*args, **kwargs):
            nonlocal save_calls
            save_calls += 1
            return await original_save(*args, **kwargs)

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport)
        monkeypatch.setattr(engine._extractor, "_save_events", save)
        token = CancellationToken()
        observed = []
        task = asyncio.create_task(
            engine.extract(ref, options, cancellation=token, observer=observed.append)
        )
        try:
            await asyncio.wait_for(sent.wait(), timeout=30)
            await asyncio.sleep(0.2)
            assert not task.done(), "LLM batch completed before cancellation could be exercised"
            started = time.monotonic()
            token.cancel()
            with pytest.raises(PipelineCancelledError):
                await asyncio.wait_for(task, timeout=10)
            report["cancel_latency_seconds"] = round(time.monotonic() - started, 4)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            monkeypatch.setattr(
                httpx.AsyncHTTPTransport, "handle_async_request", original_transport
            )
        assert len(requests) == 2, requests
        assert all(item["body_sent"] and item["transport_cancelled"] for item in requests), requests
        assert save_calls == 0
        after = [item.model_dump(mode="json") for item in await engine.load_events(baseline)]
        assert after == before
        assert [event.type for event in observed] == ["started", "cancelled"]
        report.update(
            {
                "cancelled_requests": requests,
                "cancel_save_calls": save_calls,
                "previous_events_unchanged": True,
                "stage_events": [event.type for event in observed],
            }
        )
        print("LIVE_CANCEL " + json.dumps(report, ensure_ascii=False), flush=True)
        restarted = await asyncio.wait_for(
            engine.extract(ref, options, cancellation=CancellationToken()), timeout=180
        )
        assert restarted.event_count > 0
        assert save_calls == 1
        loaded = await engine.load_events(restarted)
        assert len(loaded) == restarted.event_count
        report["restart_event_count"] = restarted.event_count
        report["restart_titles"] = [item.title for item in loaded]
    (tmp_path / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("LIVE_RESULT " + str(tmp_path / "result.json"), flush=True)
