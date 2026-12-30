"""Coordinate standalone index and extraction commits across a data source."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from weakref import WeakValueDictionary

from aimlab.sag._sqlite_write_guard import sqlite_coordination_path, sqlite_write_guard


class _StageGate:
    """Let first admissions race in SQL, but exclude standalone snapshots and rollback."""

    def __init__(self) -> None:
        self._entry = asyncio.Lock()
        self._stage = asyncio.Lock()
        self._admissions = 0

    @asynccontextmanager
    async def hold(self, *, shared_admission: bool) -> AsyncIterator[None]:
        # A queued writer holds entry while waiting for the last admission.
        # Exits never wait on entry, including cancellation during a transaction.
        async with self._entry:
            if not shared_admission or not self._admissions:
                await self._stage.acquire()
            if shared_admission:
                self._admissions += 1
        try:
            yield
        finally:
            if shared_admission:
                self._admissions -= 1
            if not self._admissions:
                self._stage.release()


_commit_gates: WeakValueDictionary[tuple[Any, ...], _StageGate] = WeakValueDictionary()


@asynccontextmanager
async def standalone_commit_guard(
    session_factory: Any, data_source_id: str, *, shared_admission: bool = False
) -> AsyncIterator[None]:
    """Serialize standalone snapshots and compensation for a shared entity namespace.

    SQLite's separate guard also covers other engines and processes on the file.
    Keep the ordinary SQL write guard independent so managed jobs and heartbeats
    can still make progress while a standalone stage waits for embeddings.
    """
    bind = getattr(session_factory, "kw", {}).get("bind")
    if bind is None and callable(session_factory):
        async with session_factory() as session:
            bind = session.get_bind()
    path = sqlite_coordination_path(bind) if bind is not None else None
    if path is not None:
        async with sqlite_write_guard(path, f"standalone-stage:{data_source_id}"):
            yield
        return

    # Network stores are shared between sessions. Coordinate local tasks across
    # engines connected to the same database without retaining pool instances.
    database = (
        (bind.dialect.name, bind.url.host, bind.url.port, bind.url.database)
        if bind is not None
        else id(session_factory)
    )
    key = (asyncio.get_running_loop(), database, data_source_id)
    gate = _commit_gates.setdefault(key, _StageGate())
    async with gate.hold(shared_admission=shared_admission):
        yield
