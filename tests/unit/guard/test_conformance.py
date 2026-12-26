from __future__ import annotations

from aimlab.sag.config import GuardConfig
from aimlab.sag.guard.providers.toolgood import ToolgoodGuard

from .conformance import assert_guard_conformance


async def test_toolgood_provider_conformance(tmp_path) -> None:
    words = tmp_path / "words.txt"
    words.write_text("restricted\n", encoding="utf-8")

    await assert_guard_conformance(
        ToolgoodGuard(GuardConfig(words_file=str(words))),
        blocking_text="restricted",
    )
