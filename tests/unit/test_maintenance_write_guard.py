"""Maintenance must not release a SQLite execution during physical vector I/O."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import select, update

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag._maintenance_store import MaintenanceStore
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.db import SAGOperation
from aimlab.sag.operations import OperationContext, ProcessSourceRequest
from aimlab.sag.pipeline import SourceDescriptor, TextSource


def _config(tmp_path) -> EngineConfig:
    return EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "data"),
        llm=LLMConfig(api_key="local", model="local"),
        embedding=EmbeddingConfig(model="local", schema_dimensions=32),
    )


def _request(data_source_id: str) -> ProcessSourceRequest:
    operation_id = str(uuid4())
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id=operation_id,
            idempotency_key=operation_id,
            request_digest="a" * 64,
            fence_scope=data_source_id,
            fence_token=1,
            owner_id=f"owner-{operation_id}",
            lease_seconds=30,
            isolation="input",
        ),
        source=TextSource(
            text="ordinary input",
            descriptor=SourceDescriptor(
                data_source_id=data_source_id, source_id=str(uuid4()), source_type="article"
            ),
        ),
    )


async def test_maintenance_waits_for_vector_write_then_rechecks_renewed_lease(tmp_path):
    config = _config(tmp_path)
    data_source_id = str(uuid4())
    async with DataEngine(config, data_source_id=data_source_id) as engine:
        await engine._ensure_source()
        store = engine._operations()
        a, b = _request(data_source_id), _request(data_source_id)
        await store.begin_process(a)
        await store.begin_process(b)
        a_execution, b_execution = await store.claim(a), await store.claim(b)
        assert a_execution is not None and b_execution is not None
        entered, release = asyncio.Event(), asyncio.Event()

        async def slow_write():
            async with store.guard_vector_write(a, execution_attempt=a_execution.state.attempts):
                # Simulate a write outliving its lease without a 31-second unit test.
                async with engine._session_factory() as session:
                    await session.execute(
                        update(SAGOperation)
                        .where(SAGOperation.operation_id == a.context.operation_id)
                        .values(lease_expires_at=datetime.now(UTC) - timedelta(seconds=1))
                    )
                    await session.commit()
                entered.set()
                await release.wait()

        writer = asyncio.create_task(slow_write())
        maintenance = None
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            maintenance = asyncio.create_task(
                MaintenanceStore(engine._session_factory).release_stale_operations(10)
            )
            await asyncio.sleep(0.2)
            assert not maintenance.done(), "maintenance must wait for the active physical writer"
            async with engine._session_factory() as session:
                a_row = await session.scalar(
                    select(SAGOperation).where(SAGOperation.operation_id == a.context.operation_id)
                )
                assert a_row is not None
                assert a_row.status == "running"
                assert a_row.owner_id == a.context.owner_id
                assert a_row.attempts == a_execution.state.attempts == 1

            heartbeat = await asyncio.wait_for(
                store.heartbeat(b, execution_attempt=b_execution.state.attempts), timeout=2
            )
            assert heartbeat.status == "running"
            assert heartbeat.attempts == b_execution.state.attempts == 1
            assert not release.is_set()
            release.set()
            await asyncio.wait_for(writer, timeout=5)
            assert await asyncio.wait_for(maintenance, timeout=5) == (0, False)
            current = await store.execution(a.context.operation_id)
            assert current is not None and current.owner_id == a.context.owner_id
            assert current.state.status == "running" and current.state.attempts == 1
        finally:
            release.set()
            tasks = [writer, *([maintenance] if maintenance is not None else [])]
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=10)


async def test_maintenance_keeps_global_limit_and_more_across_sqlite_namespaces(tmp_path):
    async with DataEngine(_config(tmp_path), data_source_id="maintenance-runtime") as engine:
        now = datetime.now(UTC)
        async with engine._session_factory() as session:
            for index, namespace in enumerate(("namespace-a", "namespace-b", "namespace-a")):
                operation_id = f"operation-{index}"
                session.add(
                    SAGOperation(
                        operation_id=operation_id,
                        data_source_id=namespace,
                        operation_type="process_source",
                        idempotency_key=operation_id,
                        request_digest="a" * 64,
                        payload_digest="b" * 64,
                        fence_scope=namespace,
                        fence_token=1,
                        status="running",
                        checkpoint="indexed",
                        owner_id=f"owner-{index}",
                        lease_expires_at=now - timedelta(seconds=3 - index),
                        attempts=1,
                        request_payload={"immutable": operation_id},
                        work_payload={"successful_chunks": [index]},
                    )
                )
            await session.commit()

        maintenance = MaintenanceStore(engine._session_factory)
        assert await maintenance.release_stale_operations(2) == (2, True)
        async with engine._session_factory() as session:
            remaining = await session.get(SAGOperation, "operation-2")
            assert remaining is not None and remaining.status == "running"
            assert remaining.owner_id == "owner-2" and remaining.attempts == 1

        assert await maintenance.release_stale_operations(2) == (1, False)
        assert await maintenance.release_stale_operations(2) == (0, False)
        async with engine._session_factory() as session:
            rows = (await session.scalars(select(SAGOperation))).all()
            assert len(rows) == 3
            for row in rows:
                index = int(row.operation_id.rsplit("-", 1)[1])
                assert row.status == "failed" and row.retryable is True
                assert row.owner_id is None and row.lease_expires_at is None
                assert row.attempts == 1
                assert row.request_payload == {"immutable": row.operation_id}
                assert row.work_payload == {"successful_chunks": [index]}
