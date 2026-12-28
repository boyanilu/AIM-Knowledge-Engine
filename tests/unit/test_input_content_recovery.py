"""Recovery must not add document size or original-file availability policies."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json

import pytest
from test_input_isolation import (
    _config,
    _image_analysis_response,
    _image_processing_request,
    _processing_request,
)

from aimlab.sag import DataEngine
from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
from aimlab.sag.pipeline import DocumentSource, FileSource


def _pause_after_parse(monkeypatch, engine):
    store = engine._operations()
    checkpoint = store.checkpoint

    async def pause(*args, **kwargs):
        state = await checkpoint(*args, **kwargs)
        if state.checkpoint == "parsed":
            raise asyncio.CancelledError
        return state

    monkeypatch.setattr(store, "checkpoint", pause)


async def test_original_larger_than_request_budget_can_be_parsed(tmp_path, monkeypatch):
    artifact = tmp_path / "original.md"
    digest = hashlib.sha256()
    block = b"original document\n" * 65536
    with artifact.open("wb") as stream:
        for _ in range(32):
            stream.write(block)
            digest.update(block)
    assert artifact.stat().st_size > 32 * 1024 * 1024
    request = _processing_request()
    request = request.model_copy(
        update={
            "source": DocumentSource(
                content="Canonical document content. " * 40,
                descriptor=request.source.descriptor,
                original_file=FileSource(path=str(artifact)),
                original_sha256=digest.hexdigest(),
            )
        }
    )
    assert len(request.model_dump_json().encode()) < 32 * 1024 * 1024
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        _pause_after_parse(monkeypatch, engine)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        state = await engine.get_operation_status(request.context.operation_id)
        assert state is not None and state.checkpoint == "parsed"


async def test_images_above_aggregate_budget_keep_per_image_limits(tmp_path, monkeypatch):
    paths = [tmp_path / f"image-{i}.png" for i in range(4)]
    content = "\n\n".join(f"![image {i}]({path.name})" for i, path in enumerate(paths))
    request, config, image = _image_processing_request(tmp_path, content=content)
    png = image.read_bytes()
    expected = set()
    for i, path in enumerate(paths):
        data = png + bytes([i]) * (9 * 1024 * 1024 - len(png))
        path.write_bytes(data)
        expected.add(hashlib.sha256(data).hexdigest())
    config.image_processing.max_concurrency = 1
    assert len(request.model_dump_json().encode()) < 32 * 1024 * 1024
    seen = set()
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:

        async def analyze(messages, **kwargs):
            data_url = messages[-1].content[-1]["image_url"]["url"]
            seen.add(hashlib.sha256(base64.b64decode(data_url.split(",", 1)[1])).hexdigest())
            return _image_analysis_response()

        monkeypatch.setattr(engine.resources.vlm, "chat_with_schema", analyze)
        _pause_after_parse(monkeypatch, engine)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        execution = await engine._operations().execution(request.context.operation_id)
        assert execution is not None and execution.state.checkpoint == "parsed"
        assert seen == expected
        assert "data:image" not in json.dumps(execution.work_payload)


@pytest.mark.parametrize("changed", ["missing", "bytes"])
@pytest.mark.parametrize("kind", ["attachment", "image"])
async def test_parsed_snapshot_resumes_without_original_input(tmp_path, monkeypatch, kind, changed):
    request, config, image = _image_processing_request(tmp_path)
    artifact = image
    if kind == "attachment":
        config = _config(tmp_path)
        artifact = tmp_path / "original.md"
        artifact.write_text("Original facts are preserved in the parsed snapshot. " * 20)
        request = request.model_copy(
            update={
                "source": DocumentSource(
                    content=artifact.read_text(),
                    descriptor=request.source.descriptor,
                    original_file=FileSource(path=str(artifact)),
                    original_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                )
            }
        )
    calls = []

    async def analyze(*args, **kwargs):
        calls.append("vlm")
        return _image_analysis_response()

    async def extract(*args, **kwargs):
        return {"type": "response", "data": {"items": []}}

    monkeypatch.setattr(BaseLLMClient, "chat_with_schema", extract)
    monkeypatch.setattr(LLMRetryClient, "chat_with_schema", extract)
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:
        if kind == "image":
            monkeypatch.setattr(engine.resources.vlm, "chat_with_schema", analyze)
        _pause_after_parse(monkeypatch, engine)
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        state = await engine.get_operation_status(request.context.operation_id)
        assert state is not None and state.checkpoint == "parsed"
    if changed == "missing":
        artifact.unlink()
    else:
        artifact.write_bytes(b"a different original")
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:
        if kind == "image":
            monkeypatch.setattr(engine.resources.vlm, "chat_with_schema", analyze)
        result = await engine.process_source(request)
        assert result.status == "succeeded", result
        assert calls == (["vlm"] if kind == "image" else [])


async def test_evicted_image_is_revalidated_before_model_use(tmp_path, monkeypatch):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    request, config, image = _image_processing_request(
        tmp_path, content=f"![first]({first.name})\n\n![second]({second.name})"
    )
    png = image.read_bytes()
    first.write_bytes(png + b"a" * (1024 - len(png)))
    second.write_bytes(png + b"b" * (1024 - len(png)))
    config.vlm.max_image_bytes = 1536
    config.image_processing.max_concurrency = 1
    changed = png + b"changed"
    seen = []
    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:
        store = engine._operations()
        begin = store.begin_process

        async def change_after_validation(*args, **kwargs):
            first.write_bytes(changed)
            return await begin(*args, **kwargs)

        async def analyze(messages, **kwargs):
            url = messages[-1].content[-1]["image_url"]["url"]
            seen.append(base64.b64decode(url.split(",", 1)[1]))
            return _image_analysis_response()

        monkeypatch.setattr(store, "begin_process", change_after_validation)
        monkeypatch.setattr(engine.resources.vlm, "chat_with_schema", analyze)
        result = await engine.process_source(request)
        assert result.status == "failed"
        assert result.failure_code == "execution_failed"
        assert result.failure_message == "execution_failed: StageInputError"
        assert result.retryable is False
        assert changed not in seen
