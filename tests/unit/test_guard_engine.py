from __future__ import annotations

from collections.abc import Sequence

from aimlab.sag import DataEngine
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
