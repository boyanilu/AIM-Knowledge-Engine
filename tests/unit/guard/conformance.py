from __future__ import annotations

from aimlab.sag.guard import (
    ContentGuard,
    GuardCapability,
    GuardLevel,
    GuardText,
)


async def assert_guard_conformance(
    guard: ContentGuard,
    *,
    blocking_text: str | None = None,
) -> None:
    await guard.warmup()
    probes = (
        GuardText(text=""),
        GuardText(text=None),
        GuardText(text="x" * 100_000),
    )
    verdicts = tuple(await guard.inspect(probes))

    assert len(verdicts) == len(probes)
    if GuardCapability.TRISTATE not in guard.capabilities:
        assert all(item.level is not GuardLevel.REVIEW for item in verdicts)

    if GuardCapability.MASKING in guard.capabilities:
        assert blocking_text is not None
        blocked = tuple(await guard.inspect((GuardText(text=blocking_text),)))
        assert len(blocked) == 1
        assert blocked[0].level is GuardLevel.BLOCK
        assert blocked[0].masked is not None
