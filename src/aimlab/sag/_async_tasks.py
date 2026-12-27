"""Protect already-started I/O that must finish before its owner can release a lock."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import TypeVar

_T = TypeVar("_T")


async def finish_on_cancel(work: Awaitable[_T]) -> _T:
    """Defer caller cancellation until work settles, including repeated cancel() calls."""
    task = asyncio.ensure_future(work)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Awaiting the bare task even once would forward the next cancellation to it.
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()  # Observe a late failure without losing the caller's cancellation.
        raise
