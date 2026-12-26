from __future__ import annotations

from collections.abc import Sequence

import pytest

from aimlab.sag.config import GuardConfig
from aimlab.sag.exceptions import ConfigError
from aimlab.sag.guard import (
    GuardText,
    GuardVerdict,
    build,
    register,
)


class DirectGuard:
    name = "direct"
    capabilities = frozenset()

    async def warmup(self) -> None:
        return None

    async def inspect(self, texts: Sequence[GuardText]) -> Sequence[GuardVerdict]:
        return tuple(GuardVerdict() for _ in texts)


def test_build_returns_direct_instance_without_registry_lookup() -> None:
    provider = DirectGuard()

    assert build(GuardConfig(provider=provider)) is provider


def test_register_resolves_named_provider() -> None:
    provider = DirectGuard()
    register("unit_direct", lambda config: provider)

    assert build(GuardConfig(provider="unit_direct")) is provider


def test_build_rejects_unknown_provider() -> None:
    with pytest.raises(ConfigError, match="GuardConfig.provider='does_not_exist'"):
        build(GuardConfig(provider="does_not_exist"))


def test_disabled_or_missing_config_builds_nothing() -> None:
    assert build(None) is None
    assert build(GuardConfig(enabled=False)) is None
