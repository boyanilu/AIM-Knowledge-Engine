"""Optional input isolation preserves released operation identities and recovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.exceptions import OperationConflictError, ResourceBusyError, StaleFenceError
from aimlab.sag.operations import (
    DeleteDataSourceRequest,
    DeleteSourceRequest,
    OperationCheckpoint,
    ProcessSourceRequest,
)

# Real SQLite setup and checkpoint commits can take seconds on Windows runners.
_STORAGE_TIMEOUT = 30


def _legacy_fixture() -> dict:
    return json.loads(
        (Path(__file__).parents[1] / "fixtures" / "durable_request_014.json").read_text()
    )


def _config(tmp_path) -> EngineConfig:
    return EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "sag"),
        llm=LLMConfig(api_key="local", model="local"),
        embedding=EmbeddingConfig(model="local", schema_dimensions=32),
    )


def _request(*, name: str = "a", token: int = 1, isolated: bool = True):
    payload = _legacy_fixture()["request"]
    payload["context"].update(
        operation_id=f"operation-{name}",
        idempotency_key=f"idem-{name}",
        fence_token=token,
    )
    if isolated:
        payload["context"]["isolation"] = "input"
    payload["source"]["descriptor"]["source_id"] = (
        "22222222-2222-2222-2222-222222222222"
        if name.startswith("a")
        else "33333333-3333-3333-3333-333333333333"
    )
    return ProcessSourceRequest.model_validate(payload)


@pytest.mark.parametrize("changed", ["llm", "embedding", "request"])
async def test_resume_rejects_changed_semantics_before_writes(tmp_path, monkeypatch, changed):
    import asyncio
    from unittest.mock import AsyncMock

    from aimlab.sag.pipeline import ArticleSource

    request = _request()
    request = request.model_copy(
        update={
            "source": ArticleSource(content="durable payload", descriptor=request.source.descriptor)
        }
    )
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        store = engine._operations()
        original = store.checkpoint

        async def pause_after_parse(*args, **kwargs):
            result = await original(*args, **kwargs)
            if result.checkpoint == "parsed":
                raise asyncio.CancelledError
            return result

        monkeypatch.setattr(store, "checkpoint", pause_after_parse)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        before = await store.execution(request.context.operation_id)
        assert before is not None and before.state.checkpoint == "parsed"

    config = _config(tmp_path)
    if changed == "request":
        request = request.model_copy(
            update={"source": request.source.model_copy(update={"content": "changed input"})}
        )
    else:
        getattr(config, changed).model = "changed-model"
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:
        ensure = AsyncMock(side_effect=AssertionError("incompatible resume must not write"))
        monkeypatch.setattr(engine._operations(), "begin_process", ensure)
        with pytest.raises(OperationConflictError):
            await engine.process_source(request)
        ensure.assert_not_awaited()
        after = await engine._operations().execution(request.context.operation_id)
        assert after == before


@pytest.mark.parametrize("removed", [False, True])
async def test_resume_rejects_changed_persisted_chunks_before_writes(
    tmp_path, monkeypatch, removed
):
    import asyncio
    from unittest.mock import AsyncMock

    from sqlalchemy import delete, update

    from aimlab.sag.db import SourceChunk
    from aimlab.sag.pipeline import ArticleSource

    request = _request()
    request = request.model_copy(
        update={
            "source": ArticleSource(
                content="durable payload", descriptor=request.source.descriptor
            ),
            "index_options": request.index_options.model_copy(update={"vector_policy": "disabled"}),
        }
    )
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        store = engine._operations()
        original = store.save_chunk_checkpoint

        async def pause_before_model(*args, **kwargs):
            await original(*args, **kwargs)
            raise asyncio.CancelledError

        monkeypatch.setattr(store, "save_chunk_checkpoint", pause_before_model)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        before = await store.execution(request.context.operation_id)
        assert before is not None and before.state.checkpoint == "indexed"
        assert before.work_payload["extraction_progress"]["chunks"] == {}
        chunk_ids = before.work_payload["extraction_progress"]["target_chunk_ids"]
        async with engine._session_factory() as session:
            statement = (
                delete(SourceChunk).where(SourceChunk.id.in_(chunk_ids))
                if removed
                else update(SourceChunk)
                .where(SourceChunk.id.in_(chunk_ids))
                .values(content="tampered")
            )
            await session.execute(statement)
            await session.commit()

    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        ensure = AsyncMock(side_effect=AssertionError("incompatible resume must not write"))
        monkeypatch.setattr(engine._operations(), "begin_process", ensure)
        with pytest.raises(OperationConflictError):
            await engine.process_source(request)
        after = await engine._operations().execution(request.context.operation_id)
        assert after == before


@pytest.mark.parametrize("changed", ["none", "credentials", "retry_limits"])
async def test_resume_allows_same_semantics_and_operational_changes(tmp_path, monkeypatch, changed):
    import asyncio

    from aimlab.sag.pipeline import ArticleSource

    request = _request()
    request = request.model_copy(
        update={
            "source": ArticleSource(content="durable payload", descriptor=request.source.descriptor)
        }
    )

    async def pause_at(engine, checkpoint):
        store = engine._operations()
        original = store.checkpoint

        async def pause(*args, **kwargs):
            state = await original(*args, **kwargs)
            if state.checkpoint == checkpoint:
                raise asyncio.CancelledError
            return state

        monkeypatch.setattr(store, "checkpoint", pause)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        return await store.execution(request.context.operation_id)

    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        before = await pause_at(engine, "parsed")

    config = _config(tmp_path)
    if changed == "credentials":
        config.llm.api_key = "rotated-llm-secret"
        config.embedding.api_key = "rotated-embedding-secret"
    elif changed == "retry_limits":
        config.llm.timeout += 1
        config.llm.max_retries += 1
        config.embedding.timeout += 1
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:
        after = await pause_at(engine, "chunked")
        assert after.state.attempts == before.state.attempts + 1
        assert after.state.checkpoint == "chunked"
        assert after.request_payload == before.request_payload
        assert "rotated-llm-secret" not in json.dumps(after.request_payload)
        assert "rotated-embedding-secret" not in json.dumps(after.request_payload)


@pytest.mark.parametrize("changed", ["bytes", "missing"])
async def test_resume_rechecks_actual_file_before_writes(tmp_path, monkeypatch, changed):
    import asyncio
    import hashlib
    from unittest.mock import AsyncMock

    from aimlab.sag.pipeline import DocumentSource, FileSource

    artifact = tmp_path / "input.md"
    artifact.write_text("# durable payload", encoding="utf-8")
    request = _request()
    file = FileSource(
        path=str(artifact), format_hint="markdown", descriptor=request.source.descriptor
    )
    source = DocumentSource(
        content="# durable payload",
        original_file=file,
        original_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        descriptor=request.source.descriptor,
    )
    request = ProcessSourceRequest.model_validate(
        {**request.model_dump(mode="json"), "source": source.model_dump(mode="json")}
    )
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        store = engine._operations()

        async def pause_before_parse(*args, **kwargs):
            raise asyncio.CancelledError

        monkeypatch.setattr(engine, "parse", pause_before_parse)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        before = await store.execution(request.context.operation_id)
        assert before.state.checkpoint == "accepted"
    if changed == "missing":
        artifact.unlink()
    else:
        artifact.write_text("# changed bytes", encoding="utf-8")
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        ensure = AsyncMock(side_effect=AssertionError("file mismatch must reject before writes"))
        monkeypatch.setattr(engine._operations(), "begin_process", ensure)
        with pytest.raises(OperationConflictError):
            await engine.process_source(request)
        assert await engine._operations().execution(request.context.operation_id) == before


async def test_completed_receipt_replay_does_not_revalidate_runtime(tmp_path, monkeypatch):
    request = _request()
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await store.begin_process(request)
        execution = await store.claim(request)
        for checkpoint in (
            OperationCheckpoint.PARSED,
            OperationCheckpoint.CHUNKED,
            OperationCheckpoint.INDEXED,
            OperationCheckpoint.EXTRACT_PREPARED,
            OperationCheckpoint.EXTRACTED,
        ):
            await store.checkpoint(
                request, checkpoint, {}, execution_attempt=execution.state.attempts
            )
        before = await store.complete_process(
            request,
            work_payload={},
            result_payload={},
            source_version="s",
            chunk_version="c",
            extract_version="e",
            chunk_count=0,
            event_count=0,
            execution_attempt=execution.state.attempts,
        )

    config = _config(tmp_path)
    config.llm.model = "changed-model"
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:

        def unexpected_validation():
            raise AssertionError("completed receipt must not depend on current model settings")

        monkeypatch.setattr(engine, "_input_runtime_fingerprint", unexpected_validation)
        after = await engine.process_source(request)
        assert after == before


@pytest.mark.parametrize("race_path", ["duplicate", "insert_conflict"])
async def test_concurrent_admission_revalidates_resume_semantics(tmp_path, monkeypatch, race_path):
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import AsyncSession

    from aimlab.sag.db import SAGOperation

    request = _request()
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        await engine._ensure_source()
        store = engine._operations()
        before = await store.begin_process(
            request, runtime_fingerprint="model-a", input_fingerprint="bytes"
        )
        original_get = AsyncSession.get
        original_scalars = AsyncSession.scalars
        hide_operation = True
        hide_duplicate = race_path == "insert_conflict"

        async def race_get(session, entity, ident, **kwargs):
            nonlocal hide_operation
            if hide_operation and entity is SAGOperation:
                hide_operation = False
                return None
            return await original_get(session, entity, ident, **kwargs)

        async def race_scalars(session, statement, *args, **kwargs):
            nonlocal hide_duplicate
            if hide_duplicate and statement.column_descriptions[0].get("entity") is SAGOperation:
                hide_duplicate = False
                # Simulate the admission reads preceding another worker's insert.
                # The real unique constraint then exercises the insert recovery path.
                statement = select(SAGOperation).where(SAGOperation.operation_id == "not-present")
            return await original_scalars(session, statement, *args, **kwargs)

        monkeypatch.setattr(AsyncSession, "get", race_get)
        monkeypatch.setattr(AsyncSession, "scalars", race_scalars)
        with pytest.raises(OperationConflictError):
            await store.begin_process(
                request, runtime_fingerprint="model-b", input_fingerprint="bytes"
            )
        assert await store.get(request.context.operation_id) == before


async def _pause(store, request) -> None:
    await store.begin_process(request)
    execution = await store.claim(request)
    assert execution is not None
    for checkpoint in (
        OperationCheckpoint.PARSED,
        OperationCheckpoint.CHUNKED,
        OperationCheckpoint.INDEXED,
    ):
        await store.checkpoint(
            request, checkpoint, {"saved": "A"}, execution_attempt=execution.state.attempts
        )
    await store.fail(
        request.context.operation_id,
        code="cancelled",
        message="paused",
        retryable=True,
        owner_id=request.context.owner_id,
        execution_attempt=execution.state.attempts,
    )


def _processing_request():
    from aimlab.sag.pipeline import ArticleSource

    request = _request()
    request = request.model_copy(
        update={
            "source": ArticleSource(
                content="\n\n".join(f"## Section {i}\n" + "durable fact " * 60 for i in range(4)),
                descriptor=request.source.descriptor,
            ),
            "chunk_options": request.chunk_options.model_copy(update={"max_tokens": 128}),
            "index_options": request.index_options.model_copy(update={"vector_policy": "disabled"}),
            "extraction_options": request.extraction_options.model_copy(
                update={
                    "enable_article_summary": False,
                    "enable_parent_summary": False,
                    "execution": request.extraction_options.execution.model_copy(
                        update={"max_concurrency": 2}
                    ),
                }
            ),
        }
    )
    return request


async def test_cooperative_pause_persists_inflight_zero_event_chunks_and_reuses_them(
    tmp_path, monkeypatch
):
    import asyncio
    from collections import Counter

    from aimlab.sag.modules.extract.extractor import ChunkExtractionSuccess
    from aimlab.sag.modules.extract.processor import ExtractionGenerationStats
    from aimlab.sag.pipeline import CancellationToken, StageEventType, StageName

    request = _processing_request()
    token = CancellationToken()
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:

        async def generate(chunk, config):
            calls.append(chunk.id)
            if len(calls) == 2:
                entered.set()
            await release.wait()
            return ChunkExtractionSuccess(
                events=(), stats=ExtractionGenerationStats(generation_attempts=1)
            )

        monkeypatch.setattr(engine._extractor, "extract_from_chunk", generate)
        task = asyncio.create_task(engine.process_source(request, cancellation=token))
        try:
            await asyncio.wait_for(entered.wait(), timeout=_STORAGE_TIMEOUT)
            # cancel() sets the shared event before either worker can resume.
            token.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=_STORAGE_TIMEOUT)
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        paused = await engine._operations().execution(request.context.operation_id)
        progress = paused.work_payload["extraction_progress"]
        assert len(progress["target_chunk_ids"]) > 2
        assert len(calls) == 2
        assert len(progress["chunks"]) == 2
        assert all(
            record["status"] == "succeeded" and record["events"] == []
            for record in progress["chunks"].values()
        )
        assert paused.owner_id is None and paused.lease_expires_at is None
        assert paused.state.retryable

        # Changing only the observer cadence is safe on an old checkpoint.
        options = request.extraction_options
        execution = options.execution.model_copy(update={"progress_interval": 1})
        resumed = request.model_copy(
            update={"extraction_options": options.model_copy(update={"execution": execution})}
        )
        assert resumed.model_dump_json() == request.model_dump_json()
        observed = []
        result = await engine.process_source(
            resumed, cancellation=CancellationToken(), observer=observed.append
        )
        assert result.status == "succeeded"
        assert len(calls) == len(progress["target_chunk_ids"])
        assert set(Counter(calls).values()) == {1}
        assert [
            event.completed
            for event in observed
            if event.stage == StageName.EXTRACT and event.type == StageEventType.PROGRESS
        ] == list(range(1, len(calls) + 1))


async def _check_cancellation(monkeypatch, store, task, cancel, *, timeout):
    """Time the interrupt up to the real lease release, then wait for the durable result."""
    import asyncio

    releasing = asyncio.Event()
    fail = store.fail

    async def record_release(*args, **kwargs):
        if kwargs.get("code") == "cancelled":
            releasing.set()
        return await fail(*args, **kwargs)

    monkeypatch.setattr(store, "fail", record_release)
    cancel()
    # A timeout on the task itself would send a second cancellation during
    # SQLite commit. The caller also verifies the persisted lease and workers.
    await asyncio.wait_for(releasing.wait(), timeout=timeout)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=_STORAGE_TIMEOUT)


@pytest.mark.parametrize("cancel_parent", [False, True])
async def test_pause_deadline_or_parent_cancel_drains_workers_and_releases_lease(
    tmp_path, monkeypatch, cancel_parent
):
    import asyncio

    import aimlab.sag.modules.extract.extractor as extractor_module
    from aimlab.sag.pipeline import CancellationToken

    monkeypatch.setattr(extractor_module, "_PAUSE_DRAIN_SECONDS", 0.03)
    request = _processing_request()
    token = CancellationToken()
    entered = asyncio.Event()
    started, stopped = [], []
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:

        async def generate(chunk, config):
            started.append(chunk.id)
            if len(started) == 2:
                entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.append(chunk.id)

        monkeypatch.setattr(engine._extractor, "extract_from_chunk", generate)
        task = asyncio.create_task(engine.process_source(request, cancellation=token))
        try:
            await asyncio.wait_for(entered.wait(), timeout=_STORAGE_TIMEOUT)
            await _check_cancellation(
                monkeypatch,
                engine._operations(),
                task,
                task.cancel if cancel_parent else token.cancel,
                timeout=1,
            )
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        paused = await engine._operations().execution(request.context.operation_id)
        assert len(started) == 2
        assert set(stopped) == set(started)
        assert paused.work_payload["extraction_progress"]["chunks"] == {}
        assert paused.owner_id is None and paused.lease_expires_at is None
        assert paused.state.retryable


@pytest.mark.parametrize("stage", ["parse", "index"])
async def test_pause_interrupts_preparation_before_extraction(tmp_path, monkeypatch, stage):
    import asyncio

    from aimlab.sag.pipeline import CancellationToken

    request = _processing_request()
    token = CancellationToken()
    entered = asyncio.Event()
    stopped = asyncio.Event()
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:

        async def blocked(*args, **kwargs):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        monkeypatch.setattr(engine, "parse" if stage == "parse" else "_index_generation", blocked)
        task = asyncio.create_task(engine.process_source(request, cancellation=token))
        try:
            await asyncio.wait_for(entered.wait(), timeout=_STORAGE_TIMEOUT)
            await _check_cancellation(
                monkeypatch, engine._operations(), task, token.cancel, timeout=0.3
            )
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert stopped.is_set()
        paused = await engine._operations().execution(request.context.operation_id)
        assert paused.state.checkpoint == ("accepted" if stage == "parse" else "chunked")
        assert paused.owner_id is None and paused.lease_expires_at is None


@pytest.mark.parametrize("changed", ["provider_schema", "local_schema", "section_content"])
async def test_resume_checks_actual_extraction_wire_before_writes(tmp_path, monkeypatch, changed):
    import asyncio
    from copy import deepcopy

    from sqlalchemy import update

    from aimlab.sag.db import ArticleSection
    from aimlab.sag.modules.extract import processor

    request = _processing_request()
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        store = engine._operations()
        original = store.save_chunk_checkpoint

        async def pause(*args, **kwargs):
            await original(*args, **kwargs)
            raise asyncio.CancelledError

        monkeypatch.setattr(store, "save_chunk_checkpoint", pause)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        before = await store.execution(request.context.operation_id)
        assert before is not None and before.state.checkpoint == "indexed"
        assert before.work_payload["extraction_progress"]["chunks"] == {}
        if changed == "section_content":
            async with engine._session_factory() as session:
                await session.execute(
                    update(ArticleSection)
                    .where(ArticleSection.article_id == request.source.descriptor.source_id)
                    .values(content="different actual extraction input")
                )
                await session.commit()

    if changed != "section_content":
        original_schema = processor.extraction_response_schema

        def changed_schema(*args, **kwargs):
            schema = deepcopy(original_schema(*args, **kwargs))
            if bool(kwargs.get("for_provider")) == (changed == "provider_schema"):
                schema["description"] = "changed wire constraint"
            return schema

        monkeypatch.setattr(processor, "extraction_response_schema", changed_schema)

    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:

        async def forbidden_write(*args, **kwargs):
            raise AssertionError("wire mismatch must reject before operation admission")

        monkeypatch.setattr(engine._operations(), "begin_process", forbidden_write)
        with pytest.raises(OperationConflictError) as caught:
            await engine.process_source(request)
        assert caught.value.details["reason"] == "resume_extraction_changed"
        assert await engine._operations().execution(request.context.operation_id) == before


def _image_processing_request(tmp_path, *, content=None):
    import hashlib

    from PIL import Image

    from aimlab.sag.config import VLMConfig
    from aimlab.sag.pipeline import DocumentSource, FileSource

    image = tmp_path / "diagram.png"
    Image.new("RGB", (64, 64), "red").save(image)
    # Match AIM's canonical document + original file. Relative references work
    # on both platforms, including when the absolute file path has a drive.
    if content is None:
        content = f"# Durable facts\n\n![diagram]({image.name})\n\n" + "fact " * 40
    original = tmp_path / "document.md"
    original.write_bytes(content.encode("utf-8"))
    request = _processing_request()
    request = ProcessSourceRequest.model_validate(
        {
            **request.model_dump(mode="json"),
            "source": DocumentSource(
                content=content,
                original_file=FileSource(path=str(original)),
                original_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                descriptor=request.source.descriptor,
            ).model_dump(mode="json"),
        }
    )
    config = _config(tmp_path)
    config.vlm = VLMConfig(api_key="local", model="local-vlm")
    return request, config, image


def _image_analysis_response():
    return {"type": "image", "analysis": {"scene": "diagram", "ocr_text": "durable facts"}}


@pytest.mark.parametrize("changed", ["bytes", "missing", "schema"])
async def test_resume_checks_actual_images_before_writes_and_models(tmp_path, monkeypatch, changed):
    import asyncio

    from PIL import Image

    from aimlab.sag.modules.load.images import analyzer

    request, config, image = _image_processing_request(tmp_path)
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:

        async def analyze(*args, **kwargs):
            return _image_analysis_response()

        monkeypatch.setattr(engine.resources.vlm, "chat_with_schema", analyze)
        store = engine._operations()

        async def pause(*args, **kwargs):
            raise asyncio.CancelledError

        monkeypatch.setattr(engine, "parse", pause)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        before = await store.execution(request.context.operation_id)
        assert before is not None and before.state.checkpoint == "accepted"
    if changed == "schema":
        monkeypatch.setitem(analyzer.IMAGE_ANALYSIS_SCHEMA, "description", "new image wire schema")
    elif changed == "bytes":
        Image.new("RGB", (64, 64), "blue").save(image)
    else:
        image.unlink()
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:

        async def forbidden_write(*args, **kwargs):
            raise AssertionError("changed image must reject before admission or VLM")

        monkeypatch.setattr(engine._operations(), "begin_process", forbidden_write)
        with pytest.raises(OperationConflictError) as caught:
            await engine.process_source(request)
        assert caught.value.details["reason"] == (
            "resume_configuration_changed" if changed == "schema" else "resume_input_changed"
        )
        assert await engine._operations().execution(request.context.operation_id) == before


async def test_image_bytes_are_bound_before_durable_admission(tmp_path, monkeypatch):
    import asyncio
    import base64
    import hashlib

    from PIL import Image

    request, config, image = _image_processing_request(tmp_path)
    original_sha = hashlib.sha256(image.read_bytes()).hexdigest()
    posted = []
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:

        async def analyze(messages, **kwargs):
            data_url = messages[-1].content[-1]["image_url"]["url"]
            posted.append(hashlib.sha256(base64.b64decode(data_url.split(",", 1)[1])).hexdigest())
            return _image_analysis_response()

        monkeypatch.setattr(engine.resources.vlm, "chat_with_schema", analyze)
        store = engine._operations()
        begin = store.begin_process

        async def change_after_validation(*args, **kwargs):
            Image.new("RGB", (64, 64), "blue").save(image)
            return await begin(*args, **kwargs)

        monkeypatch.setattr(store, "begin_process", change_after_validation)
        original = store.checkpoint

        async def pause(*args, **kwargs):
            state = await original(*args, **kwargs)
            if state.checkpoint == "parsed":
                raise asyncio.CancelledError
            return state

        monkeypatch.setattr(store, "checkpoint", pause)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        assert posted == [original_sha]
        current = await store.execution(request.context.operation_id)
        images = [
            block["metadata"]["image_enrichment"]
            for block in current.work_payload["parsed"]["blocks"]
            if "image_enrichment" in block["metadata"]
        ]
        assert [metadata["image_sha256"] for metadata in images] == [original_sha]
        await engine.parse(request.source)
        assert posted == [original_sha, hashlib.sha256(image.read_bytes()).hexdigest()]


async def test_resume_with_article_summary_keeps_successful_chunks(tmp_path, monkeypatch):
    import asyncio

    from aimlab.sag.modules.extract.extractor import ChunkExtractionSuccess
    from aimlab.sag.modules.extract.processor import ExtractionGenerationStats
    from aimlab.sag.modules.extract.summarizer import ArticleSummary, SumyArticleSummarizer

    request = _processing_request()
    request = ProcessSourceRequest.model_validate(
        {
            **request.model_dump(mode="json"),
            "extraction_options": {
                **request.extraction_options.model_dump(mode="json"),
                "enable_article_summary": True,
            },
        }
    )
    calls = []

    async def summarize(*args, **kwargs):
        return ArticleSummary(
            text="Stable document summary",
            algorithm="local-test",
            algorithm_version="1",
            content_hash="summary-hash",
        )

    async def generate(chunk, config):
        calls.append(chunk.id)
        return ChunkExtractionSuccess(
            events=(), stats=ExtractionGenerationStats(generation_attempts=1)
        )

    monkeypatch.setattr(SumyArticleSummarizer, "summarize", summarize)
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        monkeypatch.setattr(engine._extractor, "extract_from_chunk", generate)
        store = engine._operations()
        original = store.save_chunk_checkpoint

        async def pause_after_success(*args, **kwargs):
            progress = await original(*args, **kwargs)
            if kwargs.get("chunk_id") is not None:
                raise asyncio.CancelledError
            return progress

        monkeypatch.setattr(store, "save_chunk_checkpoint", pause_after_success)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        before = await store.execution(request.context.operation_id)
        saved = {
            chunk_id
            for chunk_id, record in before.work_payload["extraction_progress"]["chunks"].items()
            if record["status"] == "succeeded"
        }
        assert saved
    calls.clear()
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        monkeypatch.setattr(engine._extractor, "extract_from_chunk", generate)
        result = await engine.process_source(request)
        assert result.status == "succeeded"
        assert not saved.intersection(calls)


async def test_article_summary_cannot_commit_after_input_invalidation(tmp_path, monkeypatch):
    from aimlab.sag.db import Article
    from aimlab.sag.modules.extract.extractor import ChunkExtractionSuccess
    from aimlab.sag.modules.extract.processor import ExtractionGenerationStats
    from aimlab.sag.modules.extract.summarizer import ArticleSummary, SumyArticleSummarizer

    request = _processing_request()
    request = ProcessSourceRequest.model_validate(
        {
            **request.model_dump(mode="json"),
            "extraction_options": {
                **request.extraction_options.model_dump(mode="json"),
                "enable_article_summary": True,
            },
        }
    )
    calls = 0
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        store = engine._operations()

        async def summarize(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                deletion = DeleteSourceRequest(
                    context=request.context.model_copy(
                        update={
                            "operation_id": "delete",
                            "idempotency_key": "delete",
                            "fence_token": 2,
                        }
                    ),
                    data_source_id=request.context.fence_scope,
                    source_id=request.source.descriptor.source_id,
                )
                await store.begin_delete_source(deletion)
            return ArticleSummary(
                text="Late summary",
                algorithm="local-test",
                algorithm_version="1",
                content_hash="summary-hash",
            )

        async def generate(chunk, config):
            return ChunkExtractionSuccess(
                events=(), stats=ExtractionGenerationStats(generation_attempts=1)
            )

        monkeypatch.setattr(SumyArticleSummarizer, "summarize", summarize)
        monkeypatch.setattr(engine._extractor, "extract_from_chunk", generate)
        try:
            await engine.process_source(request)
        except (StaleFenceError, OperationConflictError):
            pass
        assert calls == 2
        async with engine._session_factory() as session:
            article = await session.get(Article, request.source.descriptor.source_id)
            assert article.summary in (None, "")
            assert "sag_summary" not in (article.extra_data or {})


@pytest.mark.parametrize(
    ("checkpoint", "artifact"),
    [
        ("parsed", "parsed"),
        ("chunked", "chunks"),
        ("indexed", "chunk_ref"),
        ("extract_prepared", "prepared_extraction"),
        ("extracted", "event_ref"),
    ],
)
@pytest.mark.parametrize("malformed", [False, True])
async def test_resume_rejects_missing_or_malformed_stage_artifacts_before_admission(
    tmp_path, monkeypatch, checkpoint, artifact, malformed
):
    import asyncio

    from sqlalchemy import update

    from aimlab.sag.db import SAGOperation
    from aimlab.sag.modules.extract.extractor import ChunkExtractionSuccess
    from aimlab.sag.modules.extract.processor import ExtractionGenerationStats

    request = _processing_request()
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:

        async def generate(chunk, config):
            return ChunkExtractionSuccess(
                events=(), stats=ExtractionGenerationStats(generation_attempts=1)
            )

        monkeypatch.setattr(engine._extractor, "extract_from_chunk", generate)
        store = engine._operations()
        original = store.checkpoint

        async def pause(*args, **kwargs):
            state = await original(*args, **kwargs)
            if state.checkpoint == checkpoint:
                raise asyncio.CancelledError
            return state

        monkeypatch.setattr(store, "checkpoint", pause)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        saved = await store.execution(request.context.operation_id)
        assert saved is not None and saved.state.checkpoint == checkpoint
        work = dict(saved.work_payload)
        if malformed:
            work[artifact] = (
                {**work[artifact], "events": None}
                if artifact == "prepared_extraction"
                else {"unexpected": "invalid artifact"}
            )
        else:
            del work[artifact]
        async with engine._session_factory() as session:
            await session.execute(
                update(SAGOperation)
                .where(SAGOperation.operation_id == request.context.operation_id)
                .values(work_payload=work)
            )
            await session.commit()
        before = await store.execution(request.context.operation_id)

    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:

        async def forbidden_write(*args, **kwargs):
            raise AssertionError("missing or malformed artifact must reject before admission")

        monkeypatch.setattr(engine._operations(), "begin_process", forbidden_write)
        with pytest.raises(OperationConflictError) as caught:
            await engine.process_source(request)
        assert caught.value.details["reason"] == "resume_artifacts_changed"
        assert await engine._operations().execution(request.context.operation_id) == before


async def test_input_capacity_rejection_precedes_operation_writes(tmp_path, monkeypatch):
    from aimlab.sag.pipeline import ParseError

    request = _processing_request()
    request = ProcessSourceRequest.model_validate(
        {
            **request.model_dump(mode="json"),
            "parse_options": {"max_chars": 10, "error_policy": "raise"},
        }
    )
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:

        async def forbidden_write(*args, **kwargs):
            raise AssertionError("input capacity must reject before admission")

        monkeypatch.setattr(engine._operations(), "begin_process", forbidden_write)
        with pytest.raises(ParseError) as caught:
            await engine.process_source(request)
        assert caught.value.code == "input_too_large"
        assert await engine._operations().execution(request.context.operation_id) is None


async def test_pause_before_prepared_commit_preserves_batch_and_skips_models_on_resume(
    tmp_path, monkeypatch
):
    import asyncio

    from aimlab.sag.modules.extract.extractor import ChunkExtractionSuccess
    from aimlab.sag.modules.extract.processor import ExtractionGenerationStats
    from aimlab.sag.pipeline import CancellationToken

    request = _processing_request()
    token = CancellationToken()
    calls = []
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:

        async def generate(chunk, config):
            calls.append(chunk.id)
            return ChunkExtractionSuccess(
                events=(), stats=ExtractionGenerationStats(generation_attempts=1)
            )

        monkeypatch.setattr(engine._extractor, "extract_from_chunk", generate)
        store = engine._operations()
        original_checkpoint = store.checkpoint

        async def pause_before_commit(*args, **kwargs):
            state = await original_checkpoint(*args, **kwargs)
            if state.checkpoint == "extract_prepared":
                token.cancel()
            return state

        monkeypatch.setattr(store, "checkpoint", pause_before_commit)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request, cancellation=token)
        before = await store.execution(request.context.operation_id)
        assert before is not None and before.state.checkpoint == "extract_prepared"
        assert "prepared_extraction" in before.work_payload
        assert before.owner_id is None and before.lease_expires_at is None
        calls_before = list(calls)
        monkeypatch.setattr(store, "checkpoint", original_checkpoint)
        result = await engine.process_source(request, cancellation=CancellationToken())
        assert result.status == "succeeded" and result.checkpoint == "ready"
        assert calls == calls_before


@pytest.mark.parametrize("isolated", [False, True])
async def test_one_mutation_slot_can_complete_a_cancellable_operation(
    tmp_path, monkeypatch, isolated
):
    from aimlab.sag.modules.extract.extractor import ChunkExtractionSuccess
    from aimlab.sag.modules.extract.processor import ExtractionGenerationStats
    from aimlab.sag.pipeline import CancellationToken
    from aimlab.sag.runtime import RuntimeResource

    request = _processing_request()
    if not isolated:
        request = request.model_copy(
            update={"context": request.context.model_copy(update={"isolation": None})}
        )
    config = _config(tmp_path)
    config.runtime_limits = config.runtime_limits.model_copy(
        update={"mutation_concurrency": 1, "acquire_timeout_seconds": 0.05}
    )
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:

        async def generate(chunk, config):
            return ChunkExtractionSuccess(
                events=(), stats=ExtractionGenerationStats(generation_attempts=1)
            )

        monkeypatch.setattr(engine._extractor, "extract_from_chunk", generate)
        result = await engine.process_source(request, cancellation=CancellationToken())
        assert result.status == "succeeded" and result.checkpoint == "ready"
        quota = engine._governor.snapshot()[RuntimeResource.MUTATION]
        assert quota.active == 0 and quota.waiting == 0 and quota.peak_active == 1


async def test_pause_while_waiting_for_mutation_slot_releases_lease(tmp_path, monkeypatch):
    import asyncio

    from aimlab.sag.pipeline import CancellationToken
    from aimlab.sag.runtime import RuntimeResource

    request = _processing_request()
    config = _config(tmp_path)
    config.runtime_limits = config.runtime_limits.model_copy(update={"mutation_concurrency": 1})
    token = CancellationToken()
    claimed = asyncio.Event()
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:
        store = engine._operations()
        original_claim = store.claim

        async def claim(*args, **kwargs):
            result = await original_claim(*args, **kwargs)
            claimed.set()
            return result

        monkeypatch.setattr(store, "claim", claim)
        async with engine._governor.slot(RuntimeResource.MUTATION):
            task = asyncio.create_task(engine.process_source(request, cancellation=token))
            try:
                await asyncio.wait_for(claimed.wait(), timeout=_STORAGE_TIMEOUT)
                await _check_cancellation(monkeypatch, store, task, token.cancel, timeout=0.3)
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            current = await store.execution(request.context.operation_id)
            assert current is not None
            assert current.state.checkpoint == "accepted" and current.state.retryable
            assert current.owner_id is None and current.lease_expires_at is None
            quota = engine._governor.snapshot()[RuntimeResource.MUTATION]
            assert quota.active == 1 and quota.waiting == 0
        async with engine._governor.slot(RuntimeResource.MUTATION):
            quota = engine._governor.snapshot()[RuntimeResource.MUTATION]
            assert quota.active == 1 and quota.waiting == 0
        assert engine._governor.snapshot()[RuntimeResource.MUTATION].active == 0


async def test_pause_after_commit_starts_returns_actual_persisted_success(
    tmp_path, monkeypatch, committed_receipt
):
    import asyncio

    from aimlab.sag.modules.extract.extractor import ChunkExtractionSuccess
    from aimlab.sag.modules.extract.processor import ExtractionGenerationStats
    from aimlab.sag.pipeline import CancellationToken

    request = _processing_request()
    token = CancellationToken()
    entered = asyncio.Event()
    release = asyncio.Event()
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:

        async def generate(chunk, config):
            return ChunkExtractionSuccess(
                events=(), stats=ExtractionGenerationStats(generation_attempts=1)
            )

        monkeypatch.setattr(engine._extractor, "extract_from_chunk", generate)
        original = engine._extract_adapter.commit_prepared_generation

        async def commit(*args, **kwargs):
            entered.set()
            await release.wait()
            return await original(*args, **kwargs)

        monkeypatch.setattr(engine._extract_adapter, "commit_prepared_generation", commit)
        task = asyncio.create_task(engine.process_source(request, cancellation=token))
        try:
            await asyncio.wait_for(entered.wait(), timeout=_STORAGE_TIMEOUT)
            token.cancel()
            release.set()
            result = await asyncio.wait_for(task, timeout=_STORAGE_TIMEOUT)
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert result.status == "succeeded"
        assert result.checkpoint == "ready"
        committed = await committed_receipt(engine, result)
        assert await engine.process_source(request) == committed


async def test_isolated_execution_binds_embedding_before_mutable_config_changes(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from aimlab.sag.core.ai.embedding import EmbeddingClient
    from aimlab.sag.modules.extract.extractor import ChunkExtractionSuccess
    from aimlab.sag.modules.extract.processor import ExtractionGenerationStats

    config = _config(tmp_path)
    request = _processing_request()
    request = request.model_copy(
        update={
            "index_options": request.index_options.model_copy(update={"vector_policy": "enabled"})
        }
    )
    models_used = []

    async def embeddings(client, input_data, **kwargs):
        models_used.append(client.model)
        texts = [input_data] if isinstance(input_data, str) else input_data
        return SimpleNamespace(
            data=[SimpleNamespace(index=i, embedding=[1.0] * 32) for i in range(len(texts))]
        )

    monkeypatch.setattr(EmbeddingClient, "_create_embeddings", embeddings)
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:
        original = engine._operations().checkpoint

        async def change_after_parse(*args, **kwargs):
            result = await original(*args, **kwargs)
            if result.checkpoint == "parsed":
                config.embedding.model = "changed-during-execution"
            return result

        async def generate(chunk, config):
            return ChunkExtractionSuccess(
                events=(), stats=ExtractionGenerationStats(generation_attempts=1)
            )

        monkeypatch.setattr(engine._operations(), "checkpoint", change_after_parse)
        monkeypatch.setattr(engine._extractor, "extract_from_chunk", generate)
        result = await engine.process_source(request)
        assert result.status == "succeeded", result.failure_message
        assert models_used and set(models_used) == {"local"}


async def test_processing_b_keeps_paused_a_replayable(tmp_path) -> None:
    a, b = _request(), _request(name="b", token=2)
    async with DataEngine(
        _config(tmp_path), data_source_id=a.source.descriptor.data_source_id
    ) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await _pause(store, a)
        await store.begin_process(b)
        execution = await store.claim(b)
        assert execution is not None
        for checkpoint in (
            OperationCheckpoint.PARSED,
            OperationCheckpoint.CHUNKED,
            OperationCheckpoint.INDEXED,
            OperationCheckpoint.EXTRACT_PREPARED,
            OperationCheckpoint.EXTRACTED,
        ):
            await store.checkpoint(b, checkpoint, {}, execution_attempt=execution.state.attempts)
        await store.complete_process(
            b,
            work_payload={},
            result_payload={},
            source_version="s",
            chunk_version="c",
            extract_version="e",
            chunk_count=0,
            event_count=0,
            execution_attempt=execution.state.attempts,
        )

        replay = await store.begin_process(a)
        assert replay.retryable is True
        resumed = await store.claim(a)
        assert resumed is not None
        assert resumed.work_payload == {"saved": "A"}


async def test_isolation_cannot_adopt_unfinished_legacy_operations(tmp_path) -> None:
    a = _request(isolated=False)
    async with DataEngine(
        _config(tmp_path), data_source_id=a.source.descriptor.data_source_id
    ) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await _pause(store, a)
        with pytest.raises(ResourceBusyError):
            await store.begin_process(_request(name="b", token=2))


async def test_isolated_range_rejects_legacy_mutation(tmp_path) -> None:
    a = _request()
    async with DataEngine(
        _config(tmp_path), data_source_id=a.source.descriptor.data_source_id
    ) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await _pause(store, a)
        with pytest.raises(OperationConflictError):
            await store.begin_process(_request(name="b", token=2, isolated=False))


async def test_first_input_creates_only_input_fence_and_delete_epoch(tmp_path) -> None:
    from sqlalchemy import select

    from aimlab.sag.db import SAGFence

    request = _request()
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        await engine._ensure_source()
        await engine._operations().begin_process(request)
        async with engine._session_factory() as session:
            scopes = (await session.scalars(select(SAGFence.fence_scope))).all()
            assert len(scopes) == 2
            assert request.context.fence_scope not in scopes


async def test_range_delete_blocks_old_inputs_and_new_admission_until_complete(tmp_path) -> None:
    a, b = _request(), _request(name="b", token=2)
    async with DataEngine(
        _config(tmp_path), data_source_id=a.source.descriptor.data_source_id
    ) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await _pause(store, a)
        await store.begin_process(b)
        deletion = DeleteDataSourceRequest(
            context=a.context.model_copy(
                update={
                    "operation_id": "delete-all",
                    "idempotency_key": "delete-all",
                    "fence_token": 3,
                }
            ),
            data_source_id=a.source.descriptor.data_source_id,
        )
        await store.begin_delete_data_source(deletion)
        await store.begin_delete_data_source(deletion)

        with pytest.raises(StaleFenceError):
            await store.claim(a)
        with pytest.raises(StaleFenceError):
            await store.claim(b)
        with pytest.raises(ResourceBusyError):
            await store.begin_process(_request(name="c", token=4))


async def test_delete_one_input_does_not_supersede_other_input(tmp_path) -> None:
    a, b = _request(), _request(name="b", token=2)
    async with DataEngine(
        _config(tmp_path), data_source_id=a.source.descriptor.data_source_id
    ) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await _pause(store, a)
        await _pause(store, b)
        deletion = DeleteSourceRequest(
            context=a.context.model_copy(
                update={"operation_id": "delete-a", "idempotency_key": "delete-a", "fence_token": 3}
            ),
            data_source_id=a.source.descriptor.data_source_id,
            source_id=a.source.descriptor.source_id,
        )
        await store.begin_delete_source(deletion)

        with pytest.raises(StaleFenceError):
            await store.claim(a)
        assert await store.claim(b) is not None


async def test_input_execution_heartbeat_keeps_its_lease(tmp_path) -> None:
    request = _request()
    async with DataEngine(
        _config(tmp_path), data_source_id=request.source.descriptor.data_source_id
    ) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await store.begin_process(request)
        execution = await store.claim(request)
        assert execution is not None

        heartbeat = await store.heartbeat(request, execution_attempt=execution.state.attempts)
        assert heartbeat.status == "running"
        assert heartbeat.attempts == 1


async def test_input_heartbeat_cannot_omit_execution_attempt(tmp_path):
    request = _request()
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await store.begin_process(request)
        assert await store.claim(request) is not None
        with pytest.raises(OperationConflictError):
            await store.heartbeat(request)


async def test_claim_cannot_cross_range_deletion_between_read_and_write(tmp_path, monkeypatch):
    request = _request()
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await store.begin_process(request)
        original_assert = store._assert_fence
        deleted = False

        async def delete_after_validation(session, row, **kwargs):
            nonlocal deleted
            await original_assert(session, row, **kwargs)
            if not deleted:
                deleted = True
                context = request.context.model_copy(
                    update={"operation_id": "delete", "idempotency_key": "delete", "fence_token": 2}
                )
                await store.begin_delete_data_source(
                    DeleteDataSourceRequest(
                        context=context, data_source_id=request.context.fence_scope
                    )
                )

        monkeypatch.setattr(store, "_assert_fence", delete_after_validation)
        assert await store.claim(request) is None
        current = await store.execution(request.context.operation_id)
        assert current is not None
        assert current.state.status == "failed" and current.state.attempts == 0
        assert current.state.failure_code == "stale_fence" and current.state.retryable is False


async def test_input_checkpoint_rejects_old_execution_with_same_owner(tmp_path) -> None:
    request = _request()
    async with DataEngine(
        _config(tmp_path), data_source_id=request.source.descriptor.data_source_id
    ) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await _pause(store, request)
        resumed = await store.claim(request)
        assert resumed is not None
        assert resumed.state.attempts == 2

        with pytest.raises((OperationConflictError, ResourceBusyError)):
            await store.checkpoint(
                request,
                OperationCheckpoint.EXTRACT_PREPARED,
                {"saved": "stale attempt"},
                execution_attempt=1,
            )
        current = await store.execution(request.context.operation_id)
        assert current is not None
        assert current.work_payload == {"saved": "A"}


async def test_expired_input_lease_rejects_old_worker_writes(tmp_path):
    from datetime import timedelta

    from sqlalchemy import update

    from aimlab.sag.db import SAGOperation
    from aimlab.sag.db.clock import database_utcnow

    request = _request()
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await store.begin_process(request)
        first = await store.claim(request)
        assert first is not None
        other = request.model_copy(
            update={"context": request.context.model_copy(update={"owner_id": "worker-2"})}
        )
        assert await store.claim(other) is None
        async with engine._session_factory() as session:
            await session.execute(
                update(SAGOperation)
                .where(SAGOperation.operation_id == request.context.operation_id)
                .values(lease_expires_at=await database_utcnow(session) - timedelta(seconds=1))
            )
            await session.commit()
        second = await store.claim(request)
        assert second is not None and second.state.attempts == 2
        with pytest.raises(ResourceBusyError):
            await store.heartbeat(request, execution_attempt=first.state.attempts)
        async with engine._session_factory() as session:
            with pytest.raises(ResourceBusyError):
                await store.guard_execution(
                    session, request, execution_attempt=first.state.attempts
                )


async def test_input_delete_rejects_old_execution_after_lease_takeover(tmp_path):
    from datetime import timedelta

    from sqlalchemy import update

    from aimlab.sag.db import SAGOperation
    from aimlab.sag.db.clock import database_utcnow

    request = _request()
    deletion = DeleteSourceRequest(
        context=request.context,
        data_source_id=request.context.fence_scope,
        source_id=request.source.descriptor.source_id,
    )
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await store.begin_delete_source(deletion)
        first = await store.claim(deletion)
        assert first is not None
        async with engine._session_factory() as session:
            await session.execute(
                update(SAGOperation)
                .where(SAGOperation.operation_id == request.context.operation_id)
                .values(lease_expires_at=await database_utcnow(session) - timedelta(seconds=1))
            )
            await session.commit()
        second = await store.claim(deletion)
        assert second is not None and second.state.attempts == 2
        with pytest.raises(ResourceBusyError):
            await store.prepare_delete(deletion, execution_attempt=first.state.attempts)
        current = await store.execution(request.context.operation_id)
        assert current is not None and current.state.checkpoint == "accepted"


async def test_maintenance_keeps_delete_epoch_after_old_receipt_purge(tmp_path):
    from datetime import timedelta

    from sqlalchemy import select, update

    from aimlab.sag._maintenance_store import MaintenanceStore
    from aimlab.sag.db import SAGFence, SAGOperation
    from aimlab.sag.db.clock import database_utcnow

    async def complete(store, request):
        await store.begin_process(request)
        execution = await store.claim(request)
        assert execution is not None
        for checkpoint in (
            OperationCheckpoint.PARSED,
            OperationCheckpoint.CHUNKED,
            OperationCheckpoint.INDEXED,
            OperationCheckpoint.EXTRACT_PREPARED,
            OperationCheckpoint.EXTRACTED,
        ):
            await store.checkpoint(
                request, checkpoint, {}, execution_attempt=execution.state.attempts
            )
        await store.complete_process(
            request,
            work_payload={},
            result_payload={},
            source_version="s",
            chunk_version="c",
            extract_version="e",
            chunk_count=0,
            event_count=0,
            execution_attempt=execution.state.attempts,
        )

    a, b = _request(), _request(name="b", token=2)
    async with DataEngine(_config(tmp_path), data_source_id=a.context.fence_scope) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await complete(store, a)
        await complete(store, b)
        await complete(store, _request(name="b-new", token=3))
        async with engine._session_factory() as session:
            scopes_before = set((await session.scalars(select(SAGFence.fence_scope))).all())
            await session.execute(
                update(SAGOperation)
                .where(SAGOperation.operation_id == b.context.operation_id)
                .values(updated_time=await database_utcnow(session) - timedelta(days=3))
            )
            await session.commit()
        deleted, has_more = await MaintenanceStore(
            engine._session_factory
        ).purge_terminal_operations(retention_days=1, limit=100)
        assert deleted == 1 and has_more is False
        assert await store.get(b.context.operation_id) is None
        async with engine._session_factory() as session:
            assert set((await session.scalars(select(SAGFence.fence_scope))).all()) == scopes_before
        with pytest.raises(OperationConflictError):
            await store.begin_process(_request(name="c", token=4, isolated=False))


@pytest.mark.parametrize("invalidated", ["delete_input", "delete_range", "old_attempt"])
async def test_relation_commit_rejects_invalidated_execution(tmp_path, invalidated) -> None:
    from types import SimpleNamespace

    from sqlalchemy import select

    from aimlab.sag.db import SourceEvent
    from aimlab.sag.modules.extract.saver import EventSaver

    request = _request()
    async with DataEngine(
        _config(tmp_path), data_source_id=request.source.descriptor.data_source_id
    ) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await _pause(store, request)
        execution = await store.claim(request)
        assert execution is not None
        attempt = execution.state.attempts
        if invalidated == "old_attempt":
            await store.fail(
                request.context.operation_id,
                code="cancelled",
                message="paused",
                retryable=True,
                owner_id=request.context.owner_id,
                execution_attempt=attempt,
            )
            assert await store.claim(request) is not None
        else:
            context = request.context.model_copy(
                update={"operation_id": "delete", "idempotency_key": "delete", "fence_token": 3}
            )
            if invalidated == "delete_input":
                await store.begin_delete_source(
                    DeleteSourceRequest(
                        context=context,
                        data_source_id=request.source.descriptor.data_source_id,
                        source_id=request.source.descriptor.source_id,
                    )
                )
            else:
                await store.begin_delete_data_source(
                    DeleteDataSourceRequest(
                        context=context, data_source_id=request.source.descriptor.data_source_id
                    )
                )

        async def guard(session):
            await store.guard_execution(session, request, execution_attempt=attempt)

        saver = EventSaver(
            session_factory=engine._session_factory,
            repositories=engine._repositories,
            embedding=object(),
        )
        event = SourceEvent(
            id="44444444-4444-4444-4444-444444444444",
            data_source_id=request.source.descriptor.data_source_id,
            source_type="ARTICLE",
            source_id=request.source.descriptor.source_id,
            generation_id=execution.state.generation_id,
            title="Late result",
            summary="",
            content="This worker must not commit",
        )
        config = SimpleNamespace(
            data_source_id=request.source.descriptor.data_source_id,
            source_type="ARTICLE",
            source_id=request.source.descriptor.source_id,
            generation_id=execution.state.generation_id,
        )
        with pytest.raises((StaleFenceError, OperationConflictError, ResourceBusyError)):
            await saver._save_to_database([event], config, operation_guard=guard)
        async with engine._session_factory() as session:
            assert (await session.scalars(select(SourceEvent))).all() == []
