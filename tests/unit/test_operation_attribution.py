from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.exceptions import SagError
from aimlab.sag.pipeline import SourceDescriptor


def _engine() -> DataEngine:
    engine = DataEngine(
        EngineConfig(
            storage_mode="normal",
            llm=LLMConfig(api_key="k", model="m"),
            embedding=EmbeddingConfig(model="e"),
        )
    )
    engine._started = True
    engine._components = object()
    return engine


def _descriptor() -> SourceDescriptor:
    return SourceDescriptor(source_type="text", data_source_id="ds-1")


def _failure(stage: str, *, operation: str | None = None) -> SagError:
    return SagError("stage failed", operation=operation, stage=stage)


@pytest.mark.parametrize("failed_stage", ["parse", "chunk", "index"])
async def test_ingest_attributes_stage_failures_to_outer_operation(
    monkeypatch: pytest.MonkeyPatch,
    failed_stage: str,
) -> None:
    engine = _engine()
    descriptor = _descriptor()
    parsed = SimpleNamespace(descriptor=descriptor)
    chunks = object()

    async def parse(*args: Any, **kwargs: Any) -> Any:
        if failed_stage == "parse":
            raise _failure("parse")
        return parsed

    async def chunk(*args: Any, **kwargs: Any) -> Any:
        if failed_stage == "chunk":
            raise _failure("chunk")
        return chunks

    async def index(*args: Any, **kwargs: Any) -> Any:
        raise _failure("index")

    monkeypatch.setattr(engine, "_parse", parse)
    monkeypatch.setattr(engine, "_chunk", chunk)
    monkeypatch.setattr(engine, "_index", index)

    with pytest.raises(SagError) as caught:
        await engine.ingest("input text", descriptor=descriptor)

    assert caught.value.operation == "ingest"
    assert caught.value.stage == failed_stage


@pytest.mark.parametrize("failed_stage", ["parse", "chunk"])
async def test_chunk_text_attributes_stage_failures_to_outer_operation(
    monkeypatch: pytest.MonkeyPatch,
    failed_stage: str,
) -> None:
    engine = _engine()

    async def parse(*args: Any, **kwargs: Any) -> Any:
        if failed_stage == "parse":
            raise _failure("parse")
        return object()

    async def chunk(*args: Any, **kwargs: Any) -> Any:
        raise _failure("chunk")

    monkeypatch.setattr(engine, "_parse", parse)
    monkeypatch.setattr(engine, "_chunk", chunk)

    with pytest.raises(SagError) as caught:
        await engine.chunk_text("input text", _descriptor())

    assert caught.value.operation == "chunk_text"
    assert caught.value.stage == failed_stage


@pytest.mark.parametrize(
    ("method_name", "args", "stage"),
    [
        ("parse", (object(),), "parse"),
        ("chunk", (object(),), "chunk"),
        ("index", (object(), _descriptor()), "index"),
        (
            "search",
            (object(),),
            "search",
        ),
    ],
)
async def test_direct_stage_methods_keep_stage_operation(
    monkeypatch: pytest.MonkeyPatch,
    method_name: str,
    args: tuple[Any, ...],
    stage: str,
) -> None:
    engine = _engine()

    async def fail(*args: Any, **kwargs: Any) -> Any:
        raise _failure(stage)

    monkeypatch.setattr(engine, f"_{method_name}", fail)

    with pytest.raises(SagError) as caught:
        await getattr(engine, method_name)(*args)

    assert caught.value.operation == method_name
    assert caught.value.stage == stage


async def test_outer_boundary_preserves_explicit_lower_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine()

    async def parse(*args: Any, **kwargs: Any) -> Any:
        raise _failure("parse", operation="source_reader")

    monkeypatch.setattr(engine, "_parse", parse)

    with pytest.raises(SagError) as caught:
        await engine.chunk_text("input text", _descriptor())

    assert caught.value.operation == "source_reader"
    assert caught.value.stage == "parse"
