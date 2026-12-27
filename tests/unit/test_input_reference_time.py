"""抽取参考时间在首次抽取时固定，恢复及旧 input 进度保持原语义。"""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

import aimlab.sag._operation_store as operation_store_module
import aimlab.sag.db.clock as clock_module
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
from aimlab.sag.db import SAGOperation
from aimlab.sag.exceptions import OperationConflictError, ResourceBusyError
from aimlab.sag.operations import OperationContext, ProcessSourceRequest, SourceReuseOptions
from aimlab.sag.pipeline import (
    CancellationToken,
    ChunkOptions,
    ExtractionOptions,
    IndexOptions,
    SourceDescriptor,
    TextSource,
)

_ACCEPTED_AT = datetime(2026, 10, 9, 23, 59, tzinfo=UTC)
_EXTRACTED_AT = datetime(2026, 10, 10, 0, 1, tzinfo=UTC)
_RESUMED_AT = datetime(2026, 10, 11, 12, 0, tzinfo=UTC)
_EXPLICIT_AT = datetime(2020, 1, 2, 3, 4, tzinfo=UTC)
_RANGE_ID = "11111111-1111-1111-1111-111111111111"
_SOURCE_ID = "22222222-2222-2222-2222-222222222222"


def _config(tmp_path):
    return EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "data"),
        llm=LLMConfig(api_key="local", model="local", max_retries=0),
        embedding=EmbeddingConfig(model="local", schema_dimensions=32, max_retries=0),
    )


def _request(*, isolated=True, explicit=False):
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id="reference-time",
            idempotency_key="reference-time",
            request_digest="a" * 64,
            fence_scope=_RANGE_ID,
            fence_token=1,
            owner_id="worker",
            isolation="input" if isolated else None,
        ),
        source=TextSource(
            text="\n\n".join(
                f"# Project {i}\nAcme completed the project today. " * 5 for i in range(3)
            ),
            descriptor=SourceDescriptor(
                data_source_id=_RANGE_ID,
                source_id=_SOURCE_ID,
                source_type="text",
                external_id="document",
            ),
        ),
        chunk_options=ChunkOptions(strategy="heading_strict", max_tokens=64),
        index_options=IndexOptions(vector_policy="disabled"),
        extraction_options=ExtractionOptions(
            timezone="UTC",
            contract="minimal",
            enable_article_summary=False,
            enable_parent_summary=False,
            execution={"max_concurrency": 1},
        ),
        reuse_options=(
            SourceReuseOptions(logical_source_id="document", reference_time=_EXPLICIT_AT)
            if explicit
            else None
        ),
    )


@pytest.fixture
def clock_and_model(monkeypatch):
    state = SimpleNamespace(now=_ACCEPTED_AT, prompt_times=[])

    async def now(session):
        return state.now.replace(tzinfo=None)

    async def empty_extraction(client, messages, response_schema=None, **kwargs):
        # Capture the actual wire prompt; parsing and both local stores stay real.
        match = re.search(
            r"(?:Current time|当前时间)[：:] (\d{4}-\d{2}-\d{2} \d{2}:\d{2})", messages[0].content
        )
        assert match is not None
        state.prompt_times.append(match.group(1))
        return {"type": "response", "data": {"items": []}}

    monkeypatch.setattr(operation_store_module, "database_utcnow", now)
    monkeypatch.setattr(clock_module, "database_utcnow", now)
    monkeypatch.setattr(BaseLLMClient, "chat_with_schema", empty_extraction)
    monkeypatch.setattr(LLMRetryClient, "chat_with_schema", empty_extraction)
    return state


def _cross_midnight_at_index(store, clock, monkeypatch):
    original = store.checkpoint

    async def checkpoint(*args, **kwargs):
        result = await original(*args, **kwargs)
        if result.checkpoint == "indexed":
            clock.now = _EXTRACTED_AT
        return result

    monkeypatch.setattr(store, "checkpoint", checkpoint)


@pytest.mark.parametrize("isolated", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
async def test_first_extraction_time_survives_restart(
    tmp_path, monkeypatch, clock_and_model, isolated, explicit
):
    clock = clock_and_model
    request = _request(isolated=isolated, explicit=explicit)
    token = CancellationToken()
    expected = "2020-01-02 03:04" if explicit else "2026-10-10 00:01"
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        store = engine._operations()
        _cross_midnight_at_index(store, clock, monkeypatch)
        original = store.save_chunk_checkpoint

        async def pause_after_saved_chunk(*args, **kwargs):
            progress = await original(*args, **kwargs)
            if kwargs.get("chunk_id") is not None:
                token.cancel()
            return progress

        monkeypatch.setattr(store, "save_chunk_checkpoint", pause_after_saved_chunk)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request, cancellation=token)
        execution = await store.execution(request.context.operation_id)
        assert execution.state.created_at == _ACCEPTED_AT
        progress = execution.work_payload["extraction_progress"]
        assert datetime.fromisoformat(progress["created_at"]).replace(tzinfo=UTC) == _EXTRACTED_AT
        assert execution.state.extraction_progress["pending_chunk_ids"]
        assert clock.prompt_times
        if isolated or explicit:
            assert set(clock.prompt_times) == {expected}
        else:
            # Preserve the released default path's local-time conversion as well
            # as its frozen checkpoint time; this fix only changes input isolation.
            expected = clock.prompt_times[0]
            assert expected != "2026-10-09 23:59"
        total = len(progress["target_chunk_ids"])

    clock.now = _RESUMED_AT
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        result = await engine.process_source(request)
        assert result.status == "succeeded", result
        assert set(clock.prompt_times) == {expected}
        assert len(clock.prompt_times) == total


async def test_reference_time_survives_pause_before_first_chunk_checkpoint(
    tmp_path, monkeypatch, clock_and_model
):
    clock = clock_and_model
    request = _request()
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        store = engine._operations()
        _cross_midnight_at_index(store, clock, monkeypatch)

        async def pause_before_checkpoint(*args, **kwargs):
            raise asyncio.CancelledError

        monkeypatch.setattr(store, "save_chunk_checkpoint", pause_before_checkpoint)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        assert not clock.prompt_times

    clock.now = _RESUMED_AT
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        result = await engine.process_source(request)
        assert result.status == "succeeded", result
        assert set(clock.prompt_times) == {"2026-10-10 00:01"}


async def test_old_input_progress_keeps_operation_reference_time(
    tmp_path, monkeypatch, clock_and_model
):
    clock = clock_and_model
    request = _request()
    token = CancellationToken()
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        store = engine._operations()
        _cross_midnight_at_index(store, clock, monkeypatch)
        original_prepare = engine._extract_adapter.prepare_generation

        async def old_reference_time(*args, **kwargs):
            kwargs["reference_time"] = _ACCEPTED_AT
            return await original_prepare(*args, **kwargs)

        monkeypatch.setattr(engine._extract_adapter, "prepare_generation", old_reference_time)
        original_save = store.save_chunk_checkpoint

        async def pause_after_saved_chunk(*args, **kwargs):
            progress = await original_save(*args, **kwargs)
            if kwargs.get("chunk_id") is not None:
                token.cancel()
            return progress

        monkeypatch.setattr(store, "save_chunk_checkpoint", pause_after_saved_chunk)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request, cancellation=token)
        async with engine._session_factory() as session:
            row = await session.get(SAGOperation, request.context.operation_id)
            work = dict(row.work_payload)
            work.pop("extraction_reference_time", None)
            row.work_payload = work
            await session.commit()
        assert set(clock.prompt_times) == {"2026-10-09 23:59"}
        total = len(work["extraction_progress"]["target_chunk_ids"])

    clock.now = _RESUMED_AT
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        result = await engine.process_source(request)
        assert result.status == "succeeded", result
        assert set(clock.prompt_times) == {"2026-10-09 23:59"}
        assert len(clock.prompt_times) == total


@pytest.mark.parametrize("stale", ["attempt", "lease"])
async def test_stale_execution_cannot_freeze_extraction_time(
    tmp_path, monkeypatch, clock_and_model, stale
):
    request = _request()
    clock = clock_and_model
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        store = engine._operations()
        original = store.checkpoint

        async def pause_after_index(*args, **kwargs):
            result = await original(*args, **kwargs)
            if result.checkpoint == "indexed":
                raise asyncio.CancelledError
            return result

        monkeypatch.setattr(store, "checkpoint", pause_after_index)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        claimed = await store.claim(request)
        attempt = claimed.state.attempts
        if stale == "attempt":
            attempt -= 1
        else:
            clock.now = _RESUMED_AT
        before = await store.execution(request.context.operation_id)
        with pytest.raises(OperationConflictError if stale == "attempt" else ResourceBusyError):
            await store.prepare_extraction_reference_time(request, execution_attempt=attempt)
        assert await store.execution(request.context.operation_id) == before
        assert not clock.prompt_times


@pytest.mark.parametrize("invalid_time", ["invalid", "2026-10-10T00:01:00"])
async def test_malformed_reference_time_rejected_before_resume_writes(
    tmp_path, monkeypatch, clock_and_model, invalid_time
):
    request = _request()
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        store = engine._operations()

        async def pause_before_checkpoint(*args, **kwargs):
            raise asyncio.CancelledError

        monkeypatch.setattr(store, "save_chunk_checkpoint", pause_before_checkpoint)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        async with engine._session_factory() as session:
            row = await session.get(SAGOperation, request.context.operation_id)
            row.work_payload = {**row.work_payload, "extraction_reference_time": invalid_time}
            await session.commit()
        before = await store.execution(request.context.operation_id)

    clock_and_model.now = _RESUMED_AT
    async with DataEngine(_config(tmp_path), data_source_id=_RANGE_ID) as engine:
        with pytest.raises(OperationConflictError) as caught:
            await engine.process_source(request)
        assert caught.value.details["reason"] == "resume_artifacts_changed"
        assert await engine._operations().execution(request.context.operation_id) == before
        assert not clock_and_model.prompt_times
