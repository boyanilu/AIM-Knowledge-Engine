"""Protect already-started I/O that must finish before its owner can release a lock."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import Any, TypeVar, overload

_T = TypeVar("_T")
_U = TypeVar("_U")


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


@overload
async def gather_or_cancel(first: Awaitable[_T], second: Awaitable[_U], /) -> tuple[_T, _U]: ...


@overload
async def gather_or_cancel(*calls: Awaitable[_T]) -> tuple[_T, ...]: ...


async def gather_or_cancel(*calls: Awaitable[Any]) -> tuple[Any, ...]:
    """Cancel and drain siblings on failure, then propagate the original exception."""
    tasks = [asyncio.ensure_future(call) for call in calls]
    group = asyncio.gather(*tasks)
    try:
        # Cancel each task exactly once. Forwarding a cancellation to gather and
        # then cancelling its siblings again can interrupt their async cleanup.
        return tuple(await asyncio.shield(group))
    except BaseException:
        for task in tasks:
            task.cancel()
        await finish_on_cancel(asyncio.gather(group, *tasks, return_exceptions=True))
        raise
