"""Keep SQLite physical writes ordered without holding its SQL writer lock."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import os
import sys
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, BinaryIO

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


_owners: ContextVar[dict[Path, asyncio.Task[Any]]] = ContextVar("sqlite_write_guard_owners")


def sqlite_coordination_path(bind: Any) -> str | None:
    """Use the real SQLite file or one temporary key per in-memory pool."""
    if bind.dialect.name != "sqlite":
        return None
    database_path = bind.url.database
    if database_path not in {None, "", ":memory:"}:
        return database_path
    return str(Path(tempfile.gettempdir()) / f"aimlab-sag-memory-{os.getpid()}-{id(bind.pool)}")


def _try_lock(handle: BinaryIO) -> bool:
    try:
        if sys.platform == "win32":
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
            return False
        raise
    return True


def _unlock(handle: BinaryIO) -> None:
    if sys.platform == "win32":
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@asynccontextmanager
async def sqlite_write_guard(database_path: str | None, data_source_id: str) -> AsyncIterator[None]:
    """Serialize one SQLite storage range across tasks and processes.

    Acquire before opening a SQL transaction. ``None`` leaves other SQL
    backends' existing transaction guards in charge. Only the current task
    can reenter; a child task inherits context but never lock ownership.
    """
    if database_path is None:
        yield
        return

    database = Path(database_path).expanduser().resolve()
    scope = hashlib.sha256(data_source_id.encode("utf-8")).hexdigest()
    lock_path = database.with_name(f".{database.name}.sag-write-{scope}.lock")
    task = asyncio.current_task()
    assert task is not None
    owners = _owners.get({})
    if owners.get(lock_path) is task:
        yield
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # Retain the inode after release: unlinking it would let newcomers lock a
    # different file while an existing waiter still refers to the old inode.
    with lock_path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")  # Windows locks the first byte.
            handle.flush()
        while not _try_lock(handle):
            # A nonblocking OS lock keeps cancellation local to this task; a
            # cancelled background thread could acquire it much later.
            await asyncio.sleep(0.05)
        token = _owners.set({**owners, lock_path: task})
        try:
            yield
        finally:
            _owners.reset(token)
            _unlock(handle)
