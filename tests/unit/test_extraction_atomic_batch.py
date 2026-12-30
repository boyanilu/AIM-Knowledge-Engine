from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from aimlab.sag._extraction_progress import ExtractionCheckpointWriteError
from aimlab.sag.engine import DataEngine
from aimlab.sag.exceptions import (
    ExtractError,
    LLMConfigurationError,
    LLMContentPolicyError,
    LLMContextLengthError,
    LLMInvalidRequestError,
    LLMTimeoutError,
    ValidationError,
)
from aimlab.sag.modules.extract.config import ExtractConfig, ExtractionWritePlan
from aimlab.sag.modules.extract.extractor import (
    ArticleSummaryBatchError,
    ChunkBatchExtractionError,
    ChunkExtractionSuccess,
    EventExtractor,
)
from aimlab.sag.modules.extract.parser import ResultParser
from aimlab.sag.modules.extract.processor import (
    EventProcessor,
    ExtractionGenerationStats,
    ExtractionRetryExhausted,
)
from aimlab.sag.modules.extract.schema import ExtractionValidationIssue
from aimlab.sag.pipeline import (
    CancellationToken,
    ExtractionBatchFailure,
    ItemFailure,
    RelatedEventContextOptions,
)
from aimlab.sag.pipeline.options import ExtractionLimits
from aimlab.sag.utils import estimate_tokens


def _config(**overrides) -> ExtractConfig:
    values = {
        "storage_mode": "normal",
        "write_plan": ExtractionWritePlan.from_storage_mode("normal"),
        "data_source_id": "ds",
        "source_type": "ARTICLE",
        "source_id": "source",
        "source_version": "sv",
        "chunk_ids": ("c1", "c2"),
        "related_events": RelatedEventContextOptions(enabled=False),
    }
    values.update(overrides)
    return ExtractConfig(**values)


def _extractor() -> EventExtractor:
    return EventExtractor(
        prompt_manager=SimpleNamespace(language="zh"),
        session_factory=object(),
        repositories=object(),
        embedding=object(),
        llm=object(),
    )


def test_extract_config_accepts_ten_validation_retries() -> None:
    assert _config(max_retries=10).max_retries == 10
    with pytest.raises(ValidationError, match="max_retries"):
        _config(max_retries=11)


def test_heading_strict_isolates_neighbour_context_but_keeps_intra_chunk_context() -> None:
    extractor = _extractor()
    previous = {"heading": "Previous", "content": "previous document"}
    intra_chunk_previous = {**previous, "intra_chunk": True}

    heading_chunk = SimpleNamespace(extra_data={"chunk_strategy": "heading_strict"})
    standard_chunk = SimpleNamespace(extra_data={"chunk_strategy": "standard"})

    assert extractor._format_previous_context_for_chunk(heading_chunk, previous) == ""
    assert "previous document" in extractor._format_previous_context_for_chunk(
        standard_chunk,
        previous,
    )
    # The anonymous-rejection split recovers context from the *same* Chunk.
    assert "previous document" in extractor._format_previous_context_for_chunk(
        heading_chunk,
        intra_chunk_previous,
    )


async def test_default_progress_reports_each_tenth_chunk_and_final_remainder() -> None:
    chunks = [SimpleNamespace(id=f"c{i}", rank=i, source_type="ARTICLE") for i in range(12)]
    cached = {
        chunk.id: ChunkExtractionSuccess(events=(), stats=ExtractionGenerationStats())
        for chunk in chunks
    }
    observed = []
    await _extractor()._process_chunks_with_agents(
        chunks,
        _config(chunk_ids=tuple(cached)),
        cached_chunks=cached,
        on_progress=lambda completed, total: observed.append((completed, total)),
    )
    assert observed == [(10, 12), (12, 12)]


async def test_concurrent_progress_uses_monotonic_completion_count(monkeypatch, caplog) -> None:
    extractor = _extractor()
    chunks = [
        SimpleNamespace(id="c1", rank=0, source_type="ARTICLE"),
        SimpleNamespace(id="c2", rank=1, source_type="ARTICLE"),
    ]
    release_first = asyncio.Event()

    async def extract_from_chunk(chunk, config):
        del config
        if chunk.id == "c1":
            await release_first.wait()
            await asyncio.sleep(0.01)
        else:
            release_first.set()
        return SimpleNamespace(events=(), stats=ExtractionGenerationStats())

    monkeypatch.setattr(extractor, "extract_from_chunk", extract_from_chunk)

    with caplog.at_level(logging.INFO, logger="aimlab.sag.extract.extractor"):
        await extractor._process_chunks_with_agents(
            chunks,
            _config(chunk_ids=("c1", "c2"), max_concurrency=2),
        )

    completion_logs = [
        record.getMessage() for record in caplog.records if "] 完成 (" in record.getMessage()
    ]
    assert "[1/2] 完成 (50%): input_index=2, events=0" in completion_logs[0]
    assert "[2/2] 完成 (100%): input_index=1, events=0" in completion_logs[1]


async def test_failed_chunk_has_one_completion_progress_log(monkeypatch, caplog) -> None:
    extractor = _extractor()
    chunk = SimpleNamespace(
        id="c1",
        rank=0,
        heading="FC Barcelona",
        content="document text",
        source_type="ARTICLE",
    )

    async def fail_extract(chunk, config):
        del chunk, config
        raise RuntimeError("invalid output")

    monkeypatch.setattr(extractor, "extract_from_chunk", fail_extract)

    with caplog.at_level(logging.ERROR, logger="aimlab.sag.extract.extractor"):
        _, failures, _, _ = await extractor._process_chunks_with_agents(
            [chunk],
            _config(chunk_ids=("c1",), max_concurrency=1),
        )

    failure_logs = [
        record.getMessage() for record in caplog.records if "] 失败 (" in record.getMessage()
    ]
    assert len(failure_logs) == 1
    assert "[1/1] 失败 (100%)" in failure_logs[0]
    assert "input_index=1" in failure_logs[0]
    assert "chunk_id=c1" in failure_logs[0]
    assert "rank=0" in failure_logs[0]
    assert "heading='FC Barcelona'" in failure_logs[0]
    assert "content_length=13" in failure_logs[0]
    assert "error=Chunk 提取失败 (RuntimeError)" in failure_logs[0]
    assert failures[0]["message"] == "Chunk 提取失败 (RuntimeError)"
    assert "invalid output" not in failure_logs[0]


@pytest.mark.parametrize(
    ("stage", "drain"),
    [
        ("_load_chunk_content", True),
        ("_load_entity_types_for_chunk", True),
        ("_extract_chunk_items_with_recovery", False),
    ],
)
async def test_cancelled_chunk_drains_reads_but_interrupts_generation(monkeypatch, stage, drain):
    extractor = _extractor()
    chunk = SimpleNamespace(id="c1", source_type="ARTICLE", chunk_length=1, extra_data={})
    started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def blocked(*args, **kwargs):
        started.set()
        await release.wait()
        finished.set()

    monkeypatch.setattr(extractor, "_load_chunk_content", AsyncMock(return_value=([1], {})))
    monkeypatch.setattr(extractor, "_load_entity_types_for_chunk", AsyncMock(return_value=[]))
    monkeypatch.setattr(extractor, stage, blocked)
    task = asyncio.create_task(extractor.extract_from_chunk(chunk, _config(chunk_min_length=0)))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set() is drain


async def test_extract_from_chunk_logs_traceback_and_chunk_context(monkeypatch, caplog) -> None:
    extractor = _extractor()
    chunk = SimpleNamespace(
        id="c1",
        rank=7,
        heading="FC Barcelona",
        content="document text",
        chunk_length=13,
        extra_data={},
        source_type="ARTICLE",
    )

    async def fail_load(chunk, config):
        del chunk, config
        raise ValueError("parser exploded")

    monkeypatch.setattr(extractor, "_load_chunk_content", fail_load)

    with caplog.at_level(logging.ERROR, logger="aimlab.sag.extract.extractor"):
        with pytest.raises(ExtractError):
            await extractor.extract_from_chunk(
                chunk,
                _config(chunk_ids=("c1",), chunk_min_length=0),
            )

    failure_record = next(
        record for record in caplog.records if record.getMessage().startswith("Chunk 提取失败:")
    )
    assert failure_record.exc_info is not None
    assert failure_record.exc_info[0] is ValueError
    assert "chunk_id=c1" in failure_record.getMessage()
    assert "heading='FC Barcelona'" in failure_record.getMessage()
    assert "content_length=13" in failure_record.getMessage()
    assert "parser exploded" in caplog.text


@pytest.mark.parametrize(
    ("cause", "expected_code", "expected_retryable"),
    [
        (LLMContentPolicyError("rejected"), "llm_content_policy_rejected", False),
        (LLMContextLengthError("too long"), "llm_context_length_exceeded", False),
        (LLMConfigurationError("bad model"), "llm_configuration_error", False),
        (LLMInvalidRequestError("provider rejected input"), "llm_invalid_request", False),
        (LLMTimeoutError("provider timed out"), "llm_timeout", True),
    ],
)
async def test_chunk_failure_preserves_safe_llm_retry_semantics(
    monkeypatch,
    cause: Exception,
    expected_code: str,
    expected_retryable: bool,
) -> None:
    extractor = _extractor()
    chunk = SimpleNamespace(id="c1", rank=0, source_type="ARTICLE")

    async def fail_extract(chunk, config):
        del chunk, config
        raise ExtractError("safe outer error") from cause

    monkeypatch.setattr(extractor, "extract_from_chunk", fail_extract)

    _, failures, _, _ = await extractor._process_chunks_with_agents(
        [chunk],
        _config(chunk_ids=("c1",), max_concurrency=1),
    )

    assert failures[0]["code"] == expected_code
    assert failures[0]["retryable"] is expected_retryable
    assert failures[0]["attempts"] == 1


async def test_anonymous_request_rejection_retries_only_the_current_chunk(monkeypatch) -> None:
    extractor = _extractor()
    calls = 0

    async def extract_once(**kwargs):
        nonlocal calls
        del kwargs
        calls += 1
        if calls == 1:
            raise LLMInvalidRequestError("anonymous 400")
        return SimpleNamespace(events=("event",), stats=ExtractionGenerationStats(1))

    async def no_sleep(delay):
        assert delay == 0.5

    monkeypatch.setattr(extractor, "_extract_chunk_items_once", extract_once)
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    result = await extractor._extract_chunk_items_with_recovery(
        chunk=SimpleNamespace(id="c1", heading="h"),
        config=_config(chunk_ids=("c1",), request_rejection_retries=1),
        content_items=[SimpleNamespace(id="s1", content="x" * 900)],
        raw_metadata={},
        entity_types=[],
    )

    assert result.events == ("event",)
    assert result.stats.generation_attempts == 2
    assert calls == 2


async def test_anonymous_request_rejection_splits_one_chunk_without_losing_provenance(
    monkeypatch,
) -> None:
    extractor = _extractor()
    seen: list[tuple[str, str]] = []

    async def extract_once(**kwargs):
        items = kwargs["content_items"]
        seen.append((items[0].id, items[0].content))
        if len(seen) == 1:
            raise LLMInvalidRequestError("anonymous 400")
        return SimpleNamespace(
            events=(f"event-{len(seen)}",),
            stats=ExtractionGenerationStats(generation_attempts=1),
        )

    monkeypatch.setattr(extractor, "_extract_chunk_items_once", extract_once)
    content = f"{'a' * 500}。{'b' * 500}"
    result = await extractor._extract_chunk_items_with_recovery(
        chunk=SimpleNamespace(id="c1", heading="h"),
        config=_config(
            chunk_ids=("c1",),
            request_rejection_retries=0,
            request_recovery_min_chars=400,
        ),
        content_items=[SimpleNamespace(id="section-1", article_id="article-1", content=content)],
        raw_metadata={},
        entity_types=[],
    )

    assert result.events == ("event-2", "event-3")
    assert result.stats.generation_attempts == 3
    assert [item[0] for item in seen] == ["section-1", "section-1", "section-1"]
    assert "".join(item[1] for item in seen[1:]) == content


async def test_short_chunk_skips_available_historical_match_before_binding(monkeypatch):
    from aimlab.sag.modules.extract.artifacts import (
        CanonicalExtractionOutput,
        ExtractionPassArtifact,
    )

    extractor = _extractor()
    config = _config(chunk_ids=("c1",))
    chunk = SimpleNamespace(
        id="c1",
        source_type="ARTICLE",
        source_id="source",
        chunk_length=4,
        content="验收合格",
        extra_data={},
    )
    item = SimpleNamespace(id="new", content=chunk.content)
    output = CanonicalExtractionOutput.from_validated(
        {"data": {"items": [{"title": "历史结果", "content": item.content, "references": [1]}]}}
    )
    artifact = SimpleNamespace(passes=[ExtractionPassArtifact(output=output, ordinals=(1,))])
    context = {"inputs": {"c1": ([item], {}, [], "full", "stable", artifact)}}
    read = AsyncMock()
    monkeypatch.setattr(extractor, "_load_chunk_content", read)
    skipped = {}
    await extractor._prepare_reuse_matches([chunk], config, skipped)
    assert skipped["inputs"] == {}
    assert not (await extractor.extract_from_chunk(chunk, config)).events
    assert not (await extractor._extract_with_reuse(chunk, config, context)).events
    read.assert_not_awaited()
    chunk.extra_data["chunk_type"] = "IMAGE"
    assert len((await extractor._extract_with_reuse(chunk, config, context)).events) == 1


@pytest.mark.parametrize("per_half", [10, 11])
async def test_recovery_halves_share_the_original_chunk_event_limit(monkeypatch, per_half):
    extractor = _extractor()
    calls = 0

    async def extract_once(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise LLMInvalidRequestError("anonymous 400")
        assert len(kwargs["content_items"][0].content) == 440
        return ChunkExtractionSuccess(
            events=tuple(object() for _ in range(per_half)),
            stats=ExtractionGenerationStats(generation_attempts=1),
        )

    monkeypatch.setattr(extractor, "_extract_chunk_items_once", extract_once)
    work = extractor._extract_chunk_items_with_recovery(
        chunk=SimpleNamespace(id="c1", heading="h"),
        config=_config(
            chunk_ids=("c1",),
            limits=ExtractionLimits(max_events_per_chunk=20),
            request_rejection_retries=0,
            request_recovery_min_chars=400,
        ),
        content_items=[SimpleNamespace(id="s1", content="x" * 880)],
        raw_metadata={},
        entity_types=[],
    )
    if per_half == 10:
        assert len((await work).events) == 20
    else:
        with pytest.raises(ExtractionRetryExhausted) as exc:
            await work
        assert exc.value.code == "max_events_exceeded"
        assert exc.value.issues[0].actual == 22
        assert exc.value.attempts == 3


async def test_known_content_policy_rejection_is_never_retried_or_split(monkeypatch) -> None:
    extractor = _extractor()
    calls = 0

    async def extract_once(**kwargs):
        nonlocal calls
        del kwargs
        calls += 1
        raise LLMContentPolicyError("policy")

    monkeypatch.setattr(extractor, "_extract_chunk_items_once", extract_once)
    with pytest.raises(LLMContentPolicyError):
        await extractor._extract_chunk_items_with_recovery(
            chunk=SimpleNamespace(id="c1", heading="h"),
            config=_config(chunk_ids=("c1",), request_rejection_retries=2),
            content_items=[SimpleNamespace(id="s1", content="x" * 900)],
            raw_metadata={},
            entity_types=[],
        )

    assert calls == 1


def test_batch_retryability_requires_every_failed_chunk_to_be_retryable() -> None:
    error = ChunkBatchExtractionError(
        [
            {"chunk_id": "c1", "retryable": True},
            {"chunk_id": "c2", "retryable": False},
        ],
        stats={"chunk_total": 2},
    )

    assert error.code == "chunk_retry_exhausted"
    assert error.retryable is False


def test_validation_retry_exhaustion_does_not_retry_the_whole_document() -> None:
    error = ExtractionRetryExhausted(
        attempts=6,
        issues=(
            ExtractionValidationIssue(
                code="entity_count_out_of_range",
                path="$.events[0].entities",
                message="output stayed outside schema",
                expected="1..10",
                actual=0,
            ),
        ),
    )

    failure = EventExtractor._chunk_failure("c1", error, "Chunk 提取失败")

    assert failure == {
        "chunk_id": "c1",
        "code": "entity_count_out_of_range",
        "message": "Chunk 提取失败",
        "retryable": False,
        "attempts": 6,
    }


@pytest.mark.parametrize(
    ("item_code", "expected_failure_code"),
    [
        ("llm_authentication_failed", "configuration_error"),
        ("llm_configuration_error", "configuration_error"),
        ("llm_content_policy_rejected", "content_policy_rejected"),
        ("llm_context_length_exceeded", "input_too_large"),
        ("llm_invalid_request", "request_rejected"),
    ],
)
def test_durable_failure_classifies_terminal_llm_chunk_errors(
    item_code: str,
    expected_failure_code: str,
) -> None:
    error = ExtractionBatchFailure(
        "one chunk failed",
        stage="extract",
        code="chunk_retry_exhausted",
        retryable=False,
        failures=(
            ItemFailure(
                item_id="c1",
                code=item_code,
                message="Chunk 提取失败",
                retryable=False,
            ),
        ),
    )

    assert DataEngine._operation_failure(error) == (False, expected_failure_code)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (LLMTimeoutError("timeout"), (True, "dependency_unavailable")),
        (LLMConfigurationError("bad model"), (False, "configuration_error")),
        (LLMContentPolicyError("rejected"), (False, "content_policy_rejected")),
        (LLMContextLengthError("too long"), (False, "input_too_large")),
        (LLMInvalidRequestError("invalid"), (False, "request_rejected")),
    ],
)
def test_durable_failure_classifies_direct_llm_errors(
    error: Exception,
    expected: tuple[bool, str],
) -> None:
    assert DataEngine._operation_failure(error) == expected


async def test_any_exhausted_chunk_prevents_saver_call(monkeypatch) -> None:
    extractor = _extractor()
    chunks = [
        SimpleNamespace(id="c1", rank=0),
        SimpleNamespace(id="c2", rank=1),
    ]
    successful_event = SimpleNamespace(chunk_id="c1", rank=0)
    save_calls = 0

    async def load_chunks(ids):
        del ids
        return chunks

    async def process_chunks(loaded, config, *, on_progress=None):
        del loaded, config, on_progress
        return (
            [successful_event],
            [
                {
                    "chunk_id": "c2",
                    "code": "entity_count_out_of_range",
                    "message": "retry exhausted",
                    "retryable": True,
                    "attempts": 6,
                }
            ],
            [ExtractionGenerationStats(generation_attempts=1)],
            {},
        )

    async def no_summary(config):
        del config
        return {"article_summary_status": "disabled"}

    async def save_events(events, config):
        nonlocal save_calls
        del events, config
        save_calls += 1

    monkeypatch.setattr(extractor, "_load_chunks", load_chunks)
    monkeypatch.setattr(extractor, "_process_chunks_with_agents", process_chunks)
    monkeypatch.setattr(extractor, "_ensure_article_summary", no_summary)
    monkeypatch.setattr(extractor, "_save_events", save_events)

    with pytest.raises(ChunkBatchExtractionError) as caught:
        await extractor.extract_batch(_config())

    assert save_calls == 0
    assert caught.value.failures[0]["chunk_id"] == "c2"
    assert caught.value.failures[0]["attempts"] == 6


@pytest.mark.parametrize(("concurrency", "failure_index"), [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("with_token", [False, True])
async def test_failed_chunk_stops_queue_and_drains_active_chunks(
    monkeypatch, concurrency, failure_index, with_token
) -> None:
    extractor = _extractor()
    chunks = [SimpleNamespace(id=f"c{i}", rank=i, source_type="ARTICLE") for i in range(1, 6)]
    started = []
    ready = asyncio.Event()
    fail = asyncio.Event()
    cleaning = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleaned = asyncio.Event()
    failed_id = chunks[failure_index].id
    token = CancellationToken() if with_token else None

    async def extract(chunk, config):
        started.append(chunk.id)
        if len(started) == concurrency:
            ready.set()
        if chunk.id == failed_id:
            await fail.wait()
            raise ExtractionRetryExhausted(attempts=config.max_retries + 1, issues=())
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release_cleanup.wait()
            cleaned.set()

    save = AsyncMock()
    monkeypatch.setattr(extractor, "_load_chunks", AsyncMock(return_value=chunks))
    monkeypatch.setattr(extractor, "_ensure_article_summary", AsyncMock(return_value={}))
    monkeypatch.setattr(extractor, "extract_from_chunk", extract)
    monkeypatch.setattr(extractor, "_save_events", save)
    before = asyncio.all_tasks()
    task = asyncio.create_task(
        extractor.extract_batch(
            _config(
                chunk_ids=tuple(chunk.id for chunk in chunks),
                max_concurrency=concurrency,
                max_retries=2,
            ),
            cancellation=token,
        )
    )
    try:
        await asyncio.wait_for(ready.wait(), timeout=2)
        fail.set()
        if concurrency > 1:
            await asyncio.wait_for(cleaning.wait(), timeout=2)
            assert not task.done(), "batch must wait for cancelled workers to finish cleanup"
        release_cleanup.set()
        with pytest.raises(ChunkBatchExtractionError) as caught:
            await asyncio.wait_for(task, timeout=2)
        assert started == [chunk.id for chunk in chunks[:concurrency]]
        assert cleaned.is_set() is (concurrency > 1)
        assert caught.value.failures == (
            {
                "chunk_id": failed_id,
                "code": "extraction_retry_exhausted",
                "message": "Chunk 提取失败 (ExtractionRetryExhausted)",
                "retryable": False,
                "attempts": 3,
            },
        )
        assert caught.value.stats["chunk_total"] == 5
        assert caught.value.stats["chunk_completed"] == 1
        assert caught.value.stats["chunk_succeeded"] == 0
        assert caught.value.stats["chunk_failed"] == 1
        assert caught.value.stats["zero_event_count"] == 0
        save.assert_not_awaited()
        if token is not None:
            assert not token.is_cancelled
        assert asyncio.all_tasks() == before
    finally:
        release_cleanup.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("recover", [False, True])
async def test_chunk_batch_preserves_validation_retries(monkeypatch, recover) -> None:
    extractor = _extractor()
    chunks = [SimpleNamespace(id=f"c{i}", rank=i, source_type="ARTICLE") for i in range(3)]
    started = []
    attempts = 0

    class LLM:
        async def chat_with_schema_once(self, messages, response_schema=None):
            nonlocal attempts
            attempts += 1
            if recover and attempts == 3:
                return {"type": "response", "data": {"items": []}}
            return {
                "type": "response",
                "data": {"items": [{"title": "Acme", "content": "Acme", "entities": []}]},
            }

    async def extract(chunk, config):
        started.append(chunk.id)
        if chunk.id != "c0":
            return ChunkExtractionSuccess(events=(), stats=ExtractionGenerationStats())
        processor = EventProcessor(
            llm_client=LLM(),
            embedding=object(),
            prompt_manager=SimpleNamespace(
                language="zh",
                prompts_dir=Path(__file__).parents[2] / "src/aimlab/sag/prompts",
            ),
            config=config,
            session_factory=object(),
            repositories=object(),
        )
        await processor.initialize([])
        await processor.process([SimpleNamespace(content="Acme")], {}, "ARTICLE")
        return ChunkExtractionSuccess(events=(), stats=processor.stats)

    monkeypatch.setattr(extractor, "extract_from_chunk", extract)
    _, failures, generation_stats, stats = await extractor._process_chunks_with_agents(
        chunks,
        _config(contract="minimal", max_retries=2, max_concurrency=1),
    )
    assert attempts == 3
    if recover:
        assert started == ["c0", "c1", "c2"]
        assert failures == []
        assert generation_stats[0].validation_retry_count == 2
        assert stats["chunk_succeeded"] == 3
    else:
        assert started == ["c0"]
        assert failures[0]["attempts"] == 3
        assert stats["chunk_succeeded"] == 0


@pytest.mark.parametrize("checkpoint_fails", [False, True])
async def test_chunk_failure_cancels_siblings_before_checkpoint_finishes(
    monkeypatch, checkpoint_fails
) -> None:
    extractor = _extractor()
    chunks = [SimpleNamespace(id=f"c{i}", rank=i, source_type="ARTICLE") for i in range(3)]
    started = []
    sibling_ready = asyncio.Event()
    cancelled = asyncio.Event()
    checkpoint_started = asyncio.Event()
    release_checkpoint = asyncio.Event()
    recorded = []

    async def extract(chunk, config):
        started.append(chunk.id)
        if chunk.id == "c0":
            await sibling_ready.wait()
            raise LLMTimeoutError("provider timed out after retries")
        sibling_ready.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def checkpoint(chunk_id, result, failure):
        checkpoint_started.set()
        await release_checkpoint.wait()
        if checkpoint_fails:
            raise ExtractionCheckpointWriteError()
        recorded.append((chunk_id, result, failure))

    monkeypatch.setattr(extractor, "extract_from_chunk", extract)
    task = asyncio.create_task(
        extractor._process_chunks_with_agents(
            chunks, _config(max_concurrency=2), on_chunk_result=checkpoint
        )
    )
    try:
        await asyncio.wait_for(checkpoint_started.wait(), timeout=2)
        await asyncio.wait_for(cancelled.wait(), timeout=2)
        assert not task.done()
        release_checkpoint.set()
        if checkpoint_fails:
            with pytest.raises(ExtractionCheckpointWriteError):
                await asyncio.wait_for(task, timeout=2)
        else:
            _, failures, _, _ = await asyncio.wait_for(task, timeout=2)
            assert recorded == [("c0", None, failures[0])]
            assert failures[0]["code"] == "llm_timeout"
            assert failures[0]["retryable"] is True
        assert started == ["c0", "c1"]
    finally:
        release_checkpoint.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_article_summary_failure_happens_before_chunk_generation(monkeypatch) -> None:
    extractor = _extractor()
    chunks = [SimpleNamespace(id="c1", rank=0)]
    process_calls = 0

    async def load_chunks(ids):
        del ids
        return chunks

    async def fail_summary(config):
        del config
        raise ValueError("summary failed")

    async def process_chunks(loaded, config):
        nonlocal process_calls
        del loaded, config
        process_calls += 1
        return [], [], [], {}

    monkeypatch.setattr(extractor, "_load_chunks", load_chunks)
    monkeypatch.setattr(extractor, "_ensure_article_summary", fail_summary)
    monkeypatch.setattr(extractor, "_process_chunks_with_agents", process_chunks)

    with pytest.raises(ArticleSummaryBatchError, match=r"\(ValueError\)"):
        await extractor.extract_batch(_config(enable_article_summary=True))

    assert process_calls == 0


async def test_empty_successful_batch_still_replaces_source_snapshot(monkeypatch) -> None:
    extractor = _extractor()
    chunks = [SimpleNamespace(id="c1", rank=0)]
    saved: list[list] = []

    async def load_chunks(ids):
        del ids
        return chunks

    async def process_chunks(loaded, config, *, on_progress=None):
        del loaded, config, on_progress
        return [], [], [ExtractionGenerationStats()], {}

    async def no_summary(config):
        del config
        return {"article_summary_status": "disabled"}

    async def save_events(events, config):
        del config
        saved.append(list(events))
        return []

    monkeypatch.setattr(extractor, "_load_chunks", load_chunks)
    monkeypatch.setattr(extractor, "_process_chunks_with_agents", process_chunks)
    monkeypatch.setattr(extractor, "_ensure_article_summary", no_summary)
    monkeypatch.setattr(extractor, "_save_events", save_events)

    result = await extractor.extract_batch(_config(chunk_ids=("c1",)))

    assert result.events == ()
    assert saved == [[]]


async def test_enabled_parent_failure_prevents_saver_call(monkeypatch) -> None:
    extractor = _extractor()
    chunks = [SimpleNamespace(id="c1", rank=0), SimpleNamespace(id="c2", rank=1)]
    events = [
        SimpleNamespace(chunk_id="c1", rank=0),
        SimpleNamespace(chunk_id="c2", rank=0),
    ]
    save_calls = 0

    async def load_chunks(ids):
        del ids
        return chunks

    async def process_chunks(loaded, config, *, on_progress=None):
        del loaded, config, on_progress
        return events, [], [ExtractionGenerationStats()], {}

    async def no_summary(config):
        del config
        return {"article_summary_status": "disabled"}

    async def fail_parent(children, config):
        del children, config
        raise RuntimeError("parent failed")

    async def save_events(saved_events, config):
        nonlocal save_calls
        del saved_events, config
        save_calls += 1

    monkeypatch.setattr(extractor, "_load_chunks", load_chunks)
    monkeypatch.setattr(extractor, "_process_chunks_with_agents", process_chunks)
    monkeypatch.setattr(extractor, "_ensure_article_summary", no_summary)
    monkeypatch.setattr(extractor, "_build_parent_event", fail_parent)
    monkeypatch.setattr(extractor, "_save_events", save_events)

    with pytest.raises(Exception, match=r"\(RuntimeError\)"):
        await extractor.extract_batch(_config(enable_parent_summary=True))
    assert save_calls == 0


def test_parent_input_budget_preserves_boundaries_and_high_priority_events() -> None:
    events = [
        SimpleNamespace(
            title=f"event-{index}-" + ("x" * 70),
            summary="summary " * 20,
            content="content " * 200,
            priority="HIGH" if index == 20 else "LOW",
        )
        for index in range(40)
    ]

    compressed, stats = EventExtractor._compress_parent_inputs(events, token_budget=500)

    retained_titles = {event.title for event in compressed}
    assert events[0].title in retained_titles
    assert events[-1].title in retained_titles
    assert events[20].title in retained_titles
    assert stats["parent_input_total"] == 40
    assert stats["parent_input_dropped"] > 0
    assert stats["parent_input_included"] == len(compressed)


def test_parent_input_budget_fails_if_protected_titles_do_not_fit() -> None:
    events = [
        SimpleNamespace(
            title=f"event-{index}-" + ("x" * 900),
            summary="",
            content="",
            priority="HIGH",
        )
        for index in range(3)
    ]

    with pytest.raises(Exception, match="token_budget"):
        EventExtractor._compress_parent_inputs(events, token_budget=500)


def test_parent_input_budget_counts_chinese_tokens() -> None:
    events = [
        SimpleNamespace(
            title=f"事项 {index}",
            summary="这是需要保留的中文摘要。" * 30,
            content="这是一段中文内容，用于验证预算不能再按四个字符一个令牌估算。" * 80,
            priority="LOW",
        )
        for index in range(12)
    ]

    compressed, stats = EventExtractor._compress_parent_inputs(events, token_budget=500)
    items = [
        {
            "id": index,
            "content": (f"标题: {event.title}\n摘要: {event.summary}\n内容: {event.content}"),
        }
        for index, event in enumerate(compressed, 1)
    ]
    payload = json.dumps(
        {"type": "request", "data": {"items": items}},
        ensure_ascii=False,
        separators=(",", ":"),
    )

    assert estimate_tokens(payload, method="tiktoken") <= 500
    assert stats["parent_input_estimated_tokens"] <= 500
    assert stats["parent_input_downgraded"] > 0


async def test_entity_associations_can_join_the_caller_transaction() -> None:
    class ScalarResult:
        @staticmethod
        def scalar_one_or_none():
            return None

    class Session:
        def __init__(self) -> None:
            self.added = []
            self.commit_calls = 0
            self.flush_calls = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            del exc_type, exc, traceback

        async def execute(self, statement):
            del statement
            return ScalarResult()

        def begin_nested(self):
            return self

        def add(self, value):
            self.added.append(value)

        async def flush(self):
            self.flush_calls += 1

        async def commit(self):
            self.commit_calls += 1

    parser = ResultParser(_config(), session_factory=object())
    event = SimpleNamespace(
        id="event",
        extra_data={
            "raw_entities": {
                "entities": [
                    {
                        "type": "organization",
                        "name": "事务内实体",
                        "description": "只应暂存，不能提前提交",
                    }
                ]
            }
        },
    )
    entity_type = SimpleNamespace(
        id="entity-type",
        type="organization",
        value_constraints=None,
    )
    session = Session()
    created_ids: set[str] = set()

    await parser.process_entity_associations(
        [event],
        [entity_type],
        session=session,
        created_entity_ids=created_ids,
    )

    assert session.commit_calls == 0
    assert session.flush_calls == 1
    assert len(session.added) == 1
    assert created_ids == {session.added[0].id}
    assert event.event_associations[0].entity_id == session.added[0].id
