from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from aimlab.sag._pipeline_adapters import BuiltinExtractAdapter
from aimlab.sag.modules.extract.extractor import EventExtractor
from aimlab.sag.pipeline import (
    CancellationToken,
    ChunkSetRef,
    ExtractionExecutionOptions,
    ExtractionOptions,
    ExtractStage,
    PipelineCancelledError,
    PipelineContext,
)


def target():
    return ChunkSetRef(
        data_source_id="ds",
        source_type="article",
        source_id="source",
        source_version="sv",
        chunk_version="cv",
        chunk_ids=("c1", "c2", "c3"),
        client_key_to_chunk_id={},
        relation_status="succeeded",
        vector_status="succeeded",
    )


@pytest.mark.parametrize("cancel_parent", [False, True])
async def test_real_adapter_cancels_active_and_queued_chunks(monkeypatch, cancel_parent):
    extractor = EventExtractor(
        prompt_manager=SimpleNamespace(language="zh"),
        session_factory=object(),
        repositories=object(),
        embedding=object(),
        llm=object(),
    )
    chunks = [SimpleNamespace(id=f"c{i}", rank=i, source_type="ARTICLE") for i in range(1, 4)]
    monkeypatch.setattr(extractor, "_load_chunks", AsyncMock(return_value=chunks))
    monkeypatch.setattr(extractor, "_ensure_article_summary", AsyncMock(return_value={}))
    save = AsyncMock()
    monkeypatch.setattr(extractor, "_save_events", save)
    started = []
    stopped = []
    ready = asyncio.Event()

    async def generate(chunk, config):
        started.append(chunk.id)
        if len(started) == 2:
            ready.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.append(chunk.id)

    monkeypatch.setattr(extractor, "extract_from_chunk", generate)
    adapter = BuiltinExtractAdapter(
        session_factory=object(),
        extractor=extractor,
        storage_mode="normal",
    )
    monkeypatch.setattr(
        adapter,
        "_resolve",
        AsyncMock(
            return_value={
                "data_source_id": "ds",
                "source_id": "source",
                "public_type": "article",
                "physical_type": "ARTICLE",
                "source_version": "sv",
                "generation_id": None,
                "chunk_ids": [chunk.id for chunk in chunks],
            }
        ),
    )
    status = AsyncMock()
    monkeypatch.setattr(adapter, "_update_source_status", status)
    token = CancellationToken()
    events = []
    task = asyncio.create_task(
        ExtractStage().run(
            target(),
            ExtractionOptions(execution=ExtractionExecutionOptions(max_concurrency=2)),
            context=PipelineContext(
                cancellation=token, extract_adapter=adapter, observer=events.append
            ),
        )
    )
    await asyncio.wait_for(ready.wait(), timeout=2)
    if cancel_parent:
        task.cancel()
        expected = asyncio.CancelledError
    else:
        token.cancel()
        expected = PipelineCancelledError
    with pytest.raises(expected):
        await asyncio.wait_for(task, timeout=2)
    assert started == ["c1", "c2"]
    assert sorted(stopped) == ["c1", "c2"]
    save.assert_not_awaited()
    status.assert_not_awaited()
    assert [event.type for event in events] == (
        ["started"] if cancel_parent else ["started", "cancelled"]
    )


async def test_pre_cancelled_token_does_not_start_adapter():
    token = CancellationToken()
    token.cancel()
    adapter = SimpleNamespace(extract=AsyncMock())
    with pytest.raises(PipelineCancelledError):
        await ExtractStage().run(
            target(),
            context=PipelineContext(
                cancellation=token,
                extract_adapter=adapter,
            ),
        )
    adapter.extract.assert_not_awaited()


async def test_stage_passes_same_token_to_external_adapter():
    token = CancellationToken()
    adapter = SimpleNamespace(extract=AsyncMock(return_value=SimpleNamespace(chunk_ids=())))
    ref = target()
    options = ExtractionOptions()
    await ExtractStage().run(
        ref,
        options,
        context=PipelineContext(
            cancellation=token,
            extract_adapter=adapter,
        ),
    )
    adapter.extract.assert_awaited_once_with(ref, options, cancellation=token)


async def test_token_success_and_failure_leave_no_watcher():
    before = asyncio.all_tasks()
    token = CancellationToken()
    assert await token.run(AsyncMock(return_value=42)) == 42
    with pytest.raises(ValueError, match="failure"):
        await token.run(AsyncMock(side_effect=ValueError("failure")))
    assert asyncio.all_tasks() == before


async def test_pause_during_commit_does_not_interrupt_atomic_write(monkeypatch):
    extractor = EventExtractor(
        prompt_manager=SimpleNamespace(language="zh"),
        session_factory=object(),
        repositories=object(),
        embedding=object(),
        llm=object(),
    )
    monkeypatch.setattr(
        extractor,
        "prepare_batch",
        AsyncMock(
            return_value=SimpleNamespace(
                events=(),
                stats={"chunk_total": 3},
            )
        ),
    )
    token = CancellationToken()
    entered = asyncio.Event()
    release = asyncio.Event()
    result = object()

    async def commit(events, config, *, stats):
        entered.set()
        await release.wait()
        return result

    monkeypatch.setattr(extractor, "commit_prepared", commit)
    task = asyncio.create_task(extractor.extract_batch(object(), cancellation=token))
    await asyncio.wait_for(entered.wait(), timeout=2)
    token.cancel()
    release.set()
    assert await asyncio.wait_for(task, timeout=2) is result


@pytest.mark.parametrize("chunk_total", [0, 3])
async def test_token_preserves_successful_and_empty_batch_behavior(monkeypatch, chunk_total):
    extractor = EventExtractor(
        prompt_manager=SimpleNamespace(language="zh"),
        session_factory=object(),
        repositories=object(),
        embedding=object(),
        llm=object(),
    )
    prepared = SimpleNamespace(events=(), stats={"chunk_total": chunk_total})
    monkeypatch.setattr(extractor, "prepare_batch", AsyncMock(return_value=prepared))
    commit = AsyncMock(return_value=prepared)
    monkeypatch.setattr(extractor, "commit_prepared", commit)
    config = object()
    assert await extractor.extract_batch(config, cancellation=CancellationToken()) is prepared
    if chunk_total:
        commit.assert_awaited_once_with([], config, stats=prepared.stats)
    else:
        commit.assert_not_awaited()
