from __future__ import annotations

from collections.abc import Sequence
from threading import Lock

import pytest

from aimlab.sag import DataEngine, EngineRuntime
from aimlab.sag.config import EmbeddingConfig, EngineConfig, GuardConfig, LLMConfig
from aimlab.sag.guard import GuardText, GuardVerdict
from aimlab.sag.guard.adapter import GuardedSearchAdapter


class WarmupGuard:
    name = "warmup"
    capabilities = frozenset()

    def __init__(self) -> None:
        self.warmups = 0

    async def warmup(self) -> None:
        self.warmups += 1

    async def inspect(self, texts: Sequence[GuardText]) -> Sequence[GuardVerdict]:
        return tuple(GuardVerdict() for _ in texts)


async def test_engine_wraps_builtin_adapter_and_warms_guard(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DEBUG", raising=False)
    guard = WarmupGuard()
    engine = DataEngine(
        EngineConfig(
            storage_mode="normal",
            data_dir=str(tmp_path / "guard-engine"),
            llm=LLMConfig(api_key="k", model="m"),
            embedding=EmbeddingConfig(model="e"),
            guard=GuardConfig(provider=guard),
        ),
        health_check=False,
    )

    await engine.start()
    try:
        assert guard.warmups == 1
        assert isinstance(engine._search_adapter, GuardedSearchAdapter)
        assert engine._guard is guard
    finally:
        await engine.aclose()

    assert engine._guard is None


class LockedGuard(WarmupGuard):
    def __init__(self) -> None:
        super().__init__()
        self.lock = Lock()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, LockedGuard)


@pytest.mark.parametrize("factory", [WarmupGuard, LockedGuard])
async def test_runtime_preserves_guard_identity_and_isolates_settings(tmp_path, factory):
    guard = factory()
    config = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path),
        llm=LLMConfig(api_key="offline", model="local"),
        embedding=EmbeddingConfig(model="local", schema_dimensions=16),
        guard=GuardConfig(provider=guard, options={"labels": ["a"]}),
    )
    runtime = EngineRuntime(config)
    try:
        assert runtime.matches(config)
        replacement = config.guard.model_copy(update={"provider": factory()})
        assert not runtime.matches(config.model_copy(update={"guard": replacement}))
        async with (
            runtime.bind("one", health_check=False) as one,
            runtime.bind("two", language="zh", health_check=False) as two,
        ):
            assert one._guard is two._guard is guard
            one._config.guard.options["labels"].append("b")
            assert not runtime.matches(one._config)
            assert runtime.matches(two._config)
            assert config.guard.options == two._config.guard.options == {"labels": ["a"]}
    finally:
        await runtime.aclose()
