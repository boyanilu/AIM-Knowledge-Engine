"""Engine instance isolation and bounded runtime admission tests."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import (
    EmbeddingConfig,
    LanceDBVectorConfig,
    LLMConfig,
    RerankConfig,
    RuntimeLimits,
)
from aimlab.sag.core.adapters.limited import LimitedLLMAdapter
from aimlab.sag.exceptions import ResourceBusyError
from aimlab.sag.runtime import RuntimeGovernor, RuntimeResource


async def test_engine_start_does_not_mutate_process_ai_configuration(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "process-model")
    monkeypatch.setenv("LLM_LANGUAGE", "zh")
    monkeypatch.setenv("OPENAI_API_KEY", "process-key")
    before = {key: os.environ.get(key) for key in ("LLM_MODEL", "LLM_LANGUAGE", "OPENAI_API_KEY")}
    first = DataEngine(
        EngineConfig(
            storage_mode="normal",
            data_dir=str(tmp_path / "first"),
            language="zh",
            llm=LLMConfig(api_key="first-key", model="first-model"),
            embedding=EmbeddingConfig(model="first-embedding"),
        ),
        health_check=False,
    )
    second = DataEngine(
        EngineConfig(
            storage_mode="normal",
            data_dir=str(tmp_path / "second"),
            language="en",
            llm=LLMConfig(api_key="second-key", model="second-model"),
            embedding=EmbeddingConfig(model="second-embedding"),
        ),
        health_check=False,
    )

    await first.start()
    await second.start()
    try:
        assert {
            key: os.environ.get(key) for key in ("LLM_MODEL", "LLM_LANGUAGE", "OPENAI_API_KEY")
        } == before
        assert first.resources.prompts.language == "zh"
        assert second.resources.prompts.language == "en"

        first_llm = first.resources.llm.inner
        second_llm = second.resources.llm.inner
        assert first_llm._model_config["model"] == "first-model"
        assert second_llm._model_config["model"] == "second-model"
        assert first_llm._model_config["api_key"] == "first-key"
        assert second_llm._model_config["api_key"] == "second-key"
        assert first_llm is not second_llm
    finally:
        await first.aclose()
        await second.aclose()


def test_engine_config_does_not_mutate_shared_nested_inputs(tmp_path) -> None:
    embedding = EmbeddingConfig(model="shared-embedding")
    rerank = RerankConfig(model="shared-rerank")
    vector = LanceDBVectorConfig(path="")

    first = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "first"),
        llm=LLMConfig(api_key="first-key", base_url="https://first.test/v1", model="first"),
        embedding=embedding,
        rerank=rerank,
        vector=vector,
    )
    second = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "second"),
        llm=LLMConfig(api_key="second-key", base_url="https://second.test/v1", model="second"),
        embedding=embedding,
        rerank=rerank,
        vector=vector,
    )

    assert embedding.api_key is None
    assert embedding.base_url is None
    assert rerank.api_key is None
    assert rerank.base_url is None
    assert vector.path == ""
    assert first.embedding is not embedding
    assert second.embedding is not embedding
    assert first.embedding.api_key == "first-key"
    assert second.embedding.api_key == "second-key"
    assert first.rerank is not None and first.rerank.api_key == "first-key"
    assert second.rerank is not None and second.rerank.api_key == "second-key"
    assert isinstance(first.vector, LanceDBVectorConfig)
    assert isinstance(second.vector, LanceDBVectorConfig)
    assert Path(first.vector.path).parts[-2:] == ("first", "lancedb")
    assert Path(second.vector.path).parts[-2:] == ("second", "lancedb")


async def test_llm_concurrency_is_bounded_and_observable() -> None:
    limits = RuntimeLimits(
        llm_concurrency=2,
        acquire_timeout_seconds=1,
    )
    governor = RuntimeGovernor(limits)
    release = asyncio.Event()
    two_active = asyncio.Event()

    class FakeLLM:
        active = 0
        peak = 0

        async def chat(self, messages, **kwargs):
            del messages, kwargs
            self.active += 1
            self.peak = max(self.peak, self.active)
            if self.active == 2:
                two_active.set()
            try:
                await release.wait()
                return "ok"
            finally:
                self.active -= 1

    inner = FakeLLM()
    adapter = LimitedLLMAdapter(inner, governor)
    tasks = [asyncio.create_task(adapter.chat([])) for _ in range(3)]
    await asyncio.wait_for(two_active.wait(), timeout=1)
    await asyncio.sleep(0)

    snapshot = governor.snapshot()[RuntimeResource.LLM]
    assert snapshot.active == 2
    assert snapshot.waiting == 1
    assert snapshot.peak_active == 2

    release.set()
    assert await asyncio.gather(*tasks) == ["ok", "ok", "ok"]
    assert inner.peak == 2


async def test_capacity_timeout_is_retryable() -> None:
    governor = RuntimeGovernor(RuntimeLimits(llm_concurrency=1, acquire_timeout_seconds=0.01))
    release = asyncio.Event()
    entered = asyncio.Event()

    class FakeLLM:
        async def chat(self, messages, **kwargs):
            del messages, kwargs
            entered.set()
            await release.wait()
            return "ok"

    adapter = LimitedLLMAdapter(FakeLLM(), governor)
    first = asyncio.create_task(adapter.chat([]))
    await entered.wait()
    with pytest.raises(ResourceBusyError, match="llm"):
        await adapter.chat([])
    release.set()
    assert await first == "ok"


async def test_governor_is_reentrant_within_one_operation() -> None:
    governor = RuntimeGovernor(RuntimeLimits(mutation_concurrency=1))
    async with governor.slot(RuntimeResource.MUTATION):
        async with governor.slot(RuntimeResource.MUTATION):
            snapshot = governor.snapshot()[RuntimeResource.MUTATION]
            assert snapshot.active == 1
            assert snapshot.waiting == 0


async def test_governor_child_task_cannot_inherit_parent_reentrancy() -> None:
    governor = RuntimeGovernor(RuntimeLimits(mutation_concurrency=1, acquire_timeout_seconds=0.01))

    async def child() -> None:
        async with governor.slot(RuntimeResource.MUTATION):
            raise AssertionError("child task bypassed the mutation limit")

    async with governor.slot(RuntimeResource.MUTATION):
        with pytest.raises(ResourceBusyError, match="mutation"):
            await asyncio.create_task(child())

        snapshot = governor.snapshot()[RuntimeResource.MUTATION]
        assert snapshot.active == 1
        assert snapshot.waiting == 0


async def test_token_cancel_after_slot_acquire_does_not_leak_capacity(monkeypatch) -> None:
    from aimlab.sag.pipeline import CancellationToken

    governor = RuntimeGovernor(RuntimeLimits(mutation_concurrency=1))
    token = CancellationToken()
    limiter = governor._limiters[RuntimeResource.MUTATION]
    original = limiter._semaphore.acquire

    async def acquire_and_cancel():
        result = await original()
        token.cancel()
        return result

    monkeypatch.setattr(limiter._semaphore, "acquire", acquire_and_cancel)
    with pytest.raises(asyncio.CancelledError):
        async with governor.slot(RuntimeResource.MUTATION, _cancellation=token):
            raise AssertionError("cancelled input entered its mutation slot")
    snapshot = governor.snapshot()[RuntimeResource.MUTATION]
    assert snapshot.active == 0 and snapshot.waiting == 0
    monkeypatch.setattr(limiter._semaphore, "acquire", original)
    async with governor.slot(RuntimeResource.MUTATION, _cancellation=CancellationToken()):
        async with governor.slot(RuntimeResource.MUTATION):
            snapshot = governor.snapshot()[RuntimeResource.MUTATION]
            assert snapshot.active == 1 and snapshot.waiting == 0
    assert governor.snapshot()[RuntimeResource.MUTATION].active == 0
