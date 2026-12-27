"""SQLite physical-write coordination remains separate from SQL leases."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

import pytest

from aimlab.sag._sqlite_write_guard import sqlite_coordination_path, sqlite_write_guard
from aimlab.sag.config import RelationalConfig
from aimlab.sag.core.storage.runtime import SqlRuntime


async def _assert_excluded(database_path: str, contender_path: str, data_source_id: str):
    waiting = asyncio.Event()
    entered = asyncio.Event()

    async def contender():
        waiting.set()
        async with sqlite_write_guard(contender_path, data_source_id):
            entered.set()

    async with sqlite_write_guard(database_path, data_source_id):
        task = asyncio.create_task(contender())
        try:
            await asyncio.wait_for(waiting.wait(), timeout=2)
            await asyncio.sleep(0.15)
            assert not entered.is_set(), "another task entered the active physical-write guard"
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
    await asyncio.wait_for(task, timeout=2)
    assert entered.is_set()


async def test_guard_excludes_another_task_with_inherited_context(tmp_path):
    """A child task must not inherit the parent's reentrant ownership."""
    database = str(tmp_path / "sag.db")
    await _assert_excluded(database, database, "shared-source")


async def test_guard_resolves_database_symlinks_before_coordinating(tmp_path):
    database = tmp_path / "sag.db"
    database.touch()
    alias = tmp_path / "alias.db"
    try:
        alias.symlink_to(database)
    except OSError as exc:
        pytest.skip(f"database symlinks are unavailable: {exc}")
    await _assert_excluded(str(database), str(alias), "shared-source")


async def test_same_task_can_nest_without_releasing_the_outer_guard(tmp_path):
    database = str(tmp_path / "sag.db")
    entered = asyncio.Event()

    async def contender():
        async with sqlite_write_guard(database, "shared-source"):
            entered.set()

    async with asyncio.timeout(2):
        async with sqlite_write_guard(database, "shared-source"):
            async with sqlite_write_guard(database, "shared-source"):
                pass
            task = asyncio.create_task(contender())
            try:
                await asyncio.sleep(0.15)
                assert not entered.is_set(), "nested exit released the outer write guard"
            except BaseException:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise
        await task
    assert entered.is_set()


@pytest.mark.parametrize("separate_database", [False, True])
async def test_distinct_storage_ranges_do_not_block_each_other(tmp_path, separate_database):
    database = str(tmp_path / "sag.db")
    contender_database = str(tmp_path / "other.db") if separate_database else database
    contender_source = "shared-source" if separate_database else "another-source"

    async def contender():
        async with sqlite_write_guard(contender_database, contender_source):
            return "entered"

    async with sqlite_write_guard(database, "shared-source"):
        assert await asyncio.wait_for(contender(), timeout=2) == "entered"


async def test_cancelled_waiter_leaves_no_lock_behind(tmp_path):
    database = str(tmp_path / "sag.db")
    waiting = asyncio.Event()

    async def contender():
        waiting.set()
        async with sqlite_write_guard(database, "shared-source"):
            return "entered"

    async with sqlite_write_guard(database, "shared-source"):
        task = asyncio.create_task(contender())
        await asyncio.wait_for(waiting.wait(), timeout=2)
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await asyncio.wait_for(contender(), timeout=2) == "entered"


async def test_cancelled_owner_releases_the_guard(tmp_path):
    database = str(tmp_path / "sag.db")
    acquired = asyncio.Event()

    async def writer():
        async with sqlite_write_guard(database, "shared-source"):
            acquired.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(writer())
    await asyncio.wait_for(acquired.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    async with asyncio.timeout(2):
        async with sqlite_write_guard(database, "shared-source"):
            pass


async def test_exception_releases_guard_and_retains_the_lock_file(tmp_path):
    database = tmp_path / "sag.db"
    async with sqlite_write_guard(str(database), "shared-source"):
        lock_files = set(tmp_path.iterdir())
        assert lock_files, "cross-process coordination needs a persistent lock file"
    with pytest.raises(RuntimeError, match="physical write failed"):
        async with sqlite_write_guard(str(database), "shared-source"):
            raise RuntimeError("physical write failed")
    assert set(tmp_path.iterdir()) == lock_files, "unlinking can split waiters across inodes"

    async def contender():
        async with sqlite_write_guard(str(database), "shared-source"):
            return "entered"

    assert await asyncio.wait_for(contender(), timeout=2) == "entered"


async def test_non_sqlite_guard_is_a_no_op(tmp_path):

    async def contender():
        async with sqlite_write_guard(None, "shared-source"):
            return "entered"

    async with sqlite_write_guard(None, "shared-source"):
        assert await asyncio.wait_for(contender(), timeout=2) == "entered"
    assert not list(tmp_path.iterdir())


_CHILD = r"""
import asyncio
import sys
from aimlab.sag._sqlite_write_guard import sqlite_write_guard

sys.stdout.reconfigure(newline="\n")

async def run():
    print("READY", flush=True)
    async with sqlite_write_guard(sys.argv[1], sys.argv[2]):
        print("ACQUIRED", flush=True)
        if sys.argv[3] == "hold":
            await asyncio.Event().wait()

asyncio.run(run())
"""


async def _child(database: Path, mode: str):
    env = dict(os.environ)
    source = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, env.get("PYTHONPATH", ""))))
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _CHILD,
        str(database),
        "shared-source",
        mode,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert process.stdout is not None
    try:
        assert await asyncio.wait_for(process.stdout.readline(), timeout=15) == b"READY\n"
    except BaseException:
        if process.returncode is None:
            process.kill()
        await process.communicate()
        raise
    return process


async def test_another_process_waits_until_the_writer_releases(tmp_path):
    database = tmp_path / "sag.db"
    process = None
    try:
        async with sqlite_write_guard(str(database), "shared-source"):
            process = await _child(database, "once")
            assert process.stdout is not None
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(process.stdout.readline(), timeout=0.2)
            assert process.returncode is None
        assert await asyncio.wait_for(process.stdout.readline(), timeout=2) == b"ACQUIRED\n"
        _, stderr = await asyncio.wait_for(process.communicate(), timeout=5)
        assert process.returncode == 0, stderr.decode()
    finally:
        if process is not None and process.returncode is None:
            process.kill()
            await process.communicate()


async def test_process_crash_releases_the_guard(tmp_path):
    database = tmp_path / "sag.db"
    process = await _child(database, "hold")
    try:
        assert process.stdout is not None
        assert await asyncio.wait_for(process.stdout.readline(), timeout=2) == b"ACQUIRED\n"
        process.kill()
        await asyncio.wait_for(process.communicate(), timeout=5)

        async def contender():
            async with sqlite_write_guard(str(database), "shared-source"):
                return "entered"

        assert await asyncio.wait_for(contender(), timeout=2) == "entered"
    finally:
        if process.returncode is None:
            process.kill()
            await process.communicate()


@pytest.mark.parametrize("memory_path", ["", ":memory:"])
async def test_same_memory_pool_remains_mutually_exclusive(tmp_path, monkeypatch, memory_path):
    monkeypatch.chdir(tmp_path)
    runtime = SqlRuntime(RelationalConfig(provider="sqlite", path=memory_path))
    try:
        path = sqlite_coordination_path(runtime.engine().sync_engine)
        assert path is not None
        await _assert_excluded(path, path, "memory-source")
    finally:
        await runtime.close()


@pytest.mark.parametrize("memory_path", ["", ":memory:"])
async def test_independent_memory_pools_do_not_share_a_write_guard(
    tmp_path, monkeypatch, memory_path
):
    monkeypatch.chdir(tmp_path)
    first = SqlRuntime(RelationalConfig(provider="sqlite", path=memory_path))
    second = SqlRuntime(RelationalConfig(provider="sqlite", path=memory_path))

    async def contender():
        async with sqlite_write_guard(
            sqlite_coordination_path(second.engine().sync_engine), "memory-source"
        ):
            return "entered"

    try:
        async with sqlite_write_guard(
            sqlite_coordination_path(first.engine().sync_engine), "memory-source"
        ):
            task = asyncio.create_task(contender())
            assert await asyncio.wait_for(task, timeout=0.2) == "entered"
    finally:
        await first.close()
        await second.close()


@pytest.mark.parametrize("memory_path", ["", ":memory:"])
async def test_memory_guard_keeps_artifacts_out_of_the_working_directory(
    tmp_path, monkeypatch, memory_path
):
    working = tmp_path / "working"
    lock_directory = tmp_path / "locks"
    working.mkdir()
    lock_directory.mkdir()
    monkeypatch.chdir(working)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(lock_directory))
    runtime = SqlRuntime(RelationalConfig(provider="sqlite", path=memory_path))
    try:
        async with sqlite_write_guard(
            sqlite_coordination_path(runtime.engine().sync_engine), "memory-source"
        ):
            pass
        assert not list(working.iterdir()), "an in-memory database must not create files in cwd"
        assert list(lock_directory.iterdir()), "memory guards belong to temporary storage"
    finally:
        await runtime.close()
