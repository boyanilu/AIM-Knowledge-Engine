"""Durable operation identity, fencing, lease, and manifest foundations."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import update

import aimlab.sag._operation_store as operation_store_module
import aimlab.sag.operations as operations_module
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag._operation_store import _generation_id, _payload_digest
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.db import SAGOperation
from aimlab.sag.db.clock import database_utcnow
from aimlab.sag.exceptions import (
    ConfigError,
    OperationConflictError,
    ResourceBusyError,
    StaleFenceError,
    ValidationError,
)
from aimlab.sag.operations import OperationCheckpoint, OperationContext, ProcessSourceRequest
from aimlab.sag.pipeline import SourceDescriptor, TextSource

DS_ID = "11111111-1111-1111-1111-111111111111"
SOURCE_ID = "22222222-2222-2222-2222-222222222222"


def _config(tmp_path) -> EngineConfig:
    return EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "sag"),
        llm=LLMConfig(api_key="local", model="local"),
        embedding=EmbeddingConfig(model="local", schema_dimensions=32),
    )


def _request(
    *,
    operation_id: str = "operation-1",
    digest: str = "a" * 64,
    token: int = 1,
    owner: str = "worker-1",
    text: str = "durable payload",
    deadline_at: datetime | None = None,
) -> ProcessSourceRequest:
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id=operation_id,
            idempotency_key=f"idem-{operation_id}",
            request_digest=digest,
            fence_scope=DS_ID,
            fence_token=token,
            owner_id=owner,
            lease_seconds=30,
            deadline_at=deadline_at,
        ),
        source=TextSource(
            text=text,
            descriptor=SourceDescriptor(
                data_source_id=DS_ID,
                source_id=SOURCE_ID,
                source_type="article",
            ),
        ),
    )


def test_durable_identifiers_and_payloads_fail_before_opening_storage(
    monkeypatch,
    tmp_path,
) -> None:
    with pytest.raises(ConfigError, match="36"):
        DataEngine(_config(tmp_path), data_source_id="d" * 37)
    with pytest.raises(ValidationError) as caught:
        OperationContext(
            operation_id="o" * 192,
            idempotency_key="idem",
            request_digest="a" * 64,
            fence_scope=DS_ID,
            fence_token=1,
            owner_id="worker",
        )
    assert caught.value.details["errors"][0]["loc"] == ["operation_id"]
    with pytest.raises(ValidationError) as invalid_source:
        ProcessSourceRequest(
            context=OperationContext(
                operation_id="operation",
                idempotency_key="idem",
                request_digest="a" * 64,
                fence_scope=DS_ID,
                fence_token=1,
                owner_id="worker",
            ),
            source=TextSource(
                text="payload",
                descriptor=SourceDescriptor(
                    data_source_id=DS_ID,
                    source_id="s" * 37,
                    source_type="article",
                ),
            ),
        )
    assert invalid_source.value.details["errors"][0]["loc"] == ["source_id"]
    monkeypatch.setattr(operations_module, "_MAX_DURABLE_REQUEST_BYTES", 256)
    with pytest.raises(ValidationError) as oversized_request:
        _request(text="payload" * 100)
    assert oversized_request.value.details["errors"][0]["loc"] == []


async def test_exact_begin_is_idempotent_and_payload_bound(tmp_path) -> None:
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        request = _request()

        first = await store.begin_process(request)
        replay = await store.begin_process(request)

        assert first.operation_id == replay.operation_id
        assert first.generation_id == replay.generation_id
        assert first.status == "accepted"
        with pytest.raises(OperationConflictError, match="does not match"):
            await store.begin_process(_request(text="different durable payload"))


async def test_mutations_require_one_namespace_fence_scope(tmp_path) -> None:
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        request = _request()
        invalid = request.model_copy(
            update={
                "context": request.context.model_copy(
                    update={"fence_scope": f"source:{DS_ID}:{SOURCE_ID}"}
                )
            }
        )

        with pytest.raises(OperationConflictError, match="data_source_id"):
            await store.begin_process(invalid)


async def test_active_execution_lease_uses_database_clock_and_blocks_takeover(
    monkeypatch,
    tmp_path,
) -> None:
    class _FarFutureWorkerClock:
        @classmethod
        def now(cls, tz=None):
            return datetime(2099, 1, 1, tzinfo=tz)

    # A worker with a bad local clock must not decide that another worker's
    # database lease has expired.
    monkeypatch.setattr(operation_store_module, "datetime", _FarFutureWorkerClock)
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        first = _request()
        await store.begin_process(first)
        claimed = await store.claim(first)
        assert claimed is not None

        assert await store.claim(first) is None
        with pytest.raises(ResourceBusyError, match="active execution lease"):
            await store.begin_process(
                _request(operation_id="operation-2", digest="b" * 64, token=2)
            )


async def test_stale_heartbeat_cannot_mutate_terminal_operation(
    monkeypatch,
    tmp_path,
) -> None:
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        request = _request()
        await store.begin_process(request)
        assert await store.claim(request) is not None

        stale_read = asyncio.Event()
        terminal_committed = asyncio.Event()

        async def pause_after_stale_read(_session, _row, _owner_id, **_kwargs) -> None:
            stale_read.set()
            await terminal_committed.wait()

        monkeypatch.setattr(store, "_assert_owner_and_fence", pause_after_stale_read)
        heartbeat = asyncio.create_task(store.heartbeat(request, execution_attempt=1))
        await stale_read.wait()

        async with engine._session_factory() as session:
            terminal_time = await database_utcnow(session)
            await session.execute(
                update(SAGOperation)
                .where(SAGOperation.operation_id == request.context.operation_id)
                .values(
                    status="succeeded",
                    checkpoint=OperationCheckpoint.READY.value,
                    owner_id=None,
                    heartbeat_at=terminal_time,
                    lease_expires_at=None,
                    updated_time=terminal_time,
                )
            )
            await session.commit()
        terminal_committed.set()

        result = await heartbeat
        assert result.status == "succeeded"
        assert result.updated_at == terminal_time.replace(tzinfo=UTC)
        async with engine._session_factory() as session:
            stored = await session.get(SAGOperation, request.context.operation_id)
            assert stored is not None
            assert stored.lease_expires_at is None
            assert stored.updated_time == terminal_time


async def test_twenty_concurrent_exact_replays_have_one_execution_owner(tmp_path) -> None:
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        request = _request()

        begun = await asyncio.gather(*(store.begin_process(request) for _ in range(20)))
        assert {item.operation_id for item in begun} == {request.context.operation_id}

        claims = await asyncio.gather(*(store.claim(request) for _ in range(20)))
        assert sum(item is not None for item in claims) == 1


async def test_two_engine_instances_share_one_durable_execution_owner(tmp_path) -> None:
    """Process-local locks are irrelevant; the shared database owns the race."""

    config = _config(tmp_path)
    async with (
        DataEngine(config, data_source_id=DS_ID) as first_engine,
        DataEngine(config, data_source_id=DS_ID) as second_engine,
    ):
        await first_engine._ensure_source()
        await second_engine._ensure_source()
        first_store = first_engine._operations()
        second_store = second_engine._operations()
        request = _request()

        begun = await asyncio.gather(
            first_store.begin_process(request),
            second_store.begin_process(request),
        )
        assert begun[0] == begun[1]

        claims = await asyncio.gather(
            first_store.claim(request),
            second_store.claim(request),
        )
        assert sum(item is not None for item in claims) == 1


async def test_two_engines_can_concurrently_ensure_one_namespace(tmp_path) -> None:
    config = _config(tmp_path)
    async with (
        DataEngine(config, data_source_id=DS_ID) as first_engine,
        DataEngine(config, data_source_id=DS_ID) as second_engine,
    ):
        ensured = await asyncio.gather(
            *(first_engine._ensure_source() for _ in range(10)),
            *(second_engine._ensure_source() for _ in range(10)),
        )

        assert set(ensured) == {DS_ID}


async def test_expired_lease_is_durable_retryable_failure(tmp_path) -> None:
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        request = _request()
        await store.begin_process(request)
        assert await store.claim(request) is not None

        async with engine._session_factory() as session:
            now = await database_utcnow(session)
            await session.execute(
                update(SAGOperation)
                .where(SAGOperation.operation_id == request.context.operation_id)
                .values(lease_expires_at=now - timedelta(seconds=1))
            )
            await session.commit()

        expired = await store.get(request.context.operation_id)
        assert expired is not None
        assert expired.status == "failed"
        assert expired.retryable is True
        assert expired.failure_code == "execution_failed"

        reclaimed = await store.claim(request)
        assert reclaimed is not None
        assert reclaimed.state.attempts == 2


async def test_expired_delivery_deadline_allows_exact_replay_with_new_deadline(tmp_path) -> None:
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        expired = _request(deadline_at=datetime.now(UTC) - timedelta(seconds=1))

        await store.begin_process(expired)
        assert await store.claim(expired) is None
        failed = await store.get(expired.context.operation_id)
        assert failed is not None
        assert failed.status == "failed"
        assert failed.failure_code == "deadline_exceeded"
        assert failed.retryable is True

        replay = expired.model_copy(
            update={
                "context": expired.context.model_copy(
                    update={"deadline_at": datetime.now(UTC) + timedelta(minutes=1)}
                )
            }
        )
        reclaimed = await store.claim(replay)
        assert reclaimed is not None
        assert reclaimed.state.attempts == 1


async def test_new_fence_after_terminal_failure_rejects_old_replay(tmp_path) -> None:
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        first = _request()
        await store.begin_process(first)
        claimed = await store.claim(first)
        assert claimed is not None
        await store.fail(
            first.context.operation_id,
            code="execution_failed",
            message="retry elsewhere",
            retryable=True,
            owner_id=first.context.owner_id,
            execution_attempt=claimed.state.attempts,
        )

        second = _request(operation_id="operation-2", digest="b" * 64, token=2)
        accepted = await store.begin_process(second)
        assert accepted.fence_token == 2
        with pytest.raises(StaleFenceError, match="stale"):
            await store.begin_process(first)


async def test_chunk_checkpoint_merges_parallel_writes_and_checks_execution(tmp_path):
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        request = _request()
        await store.begin_process(request)
        execution = await store.claim(request)
        for checkpoint in (
            OperationCheckpoint.PARSED,
            OperationCheckpoint.CHUNKED,
            OperationCheckpoint.INDEXED,
        ):
            await store.checkpoint(
                request,
                checkpoint,
                {"retained": "value"},
                execution_attempt=execution.state.attempts,
            )
        chunk_ids = tuple(f"c{i}" for i in range(12))

        async def save(chunk_id=None, outcome=None, **changes):
            params = {
                "execution_attempt": execution.state.attempts,
                "fingerprint": "frozen",
                "chunk_ids": chunk_ids,
                "chunk_id": chunk_id,
                "outcome": outcome,
            }
            params.update(changes)
            return await store.save_chunk_checkpoint(request, **params)

        await save()
        good = {"status": "succeeded", "events": [], "stats": {}, "attempts": 1}
        await asyncio.gather(*(save(key, good) for key in chunk_ids))
        state = await store.execution(request.context.operation_id)
        assert state.work_payload["retained"] == "value"
        assert set(state.work_payload["extraction_progress"]["chunks"]) == set(chunk_ids)
        assert state.state.extraction_progress["chunk_succeeded"] == 12
        # Duplicate completions cannot replace successful results or add attempts.
        await save("c0", {**good, "attempts": 2})
        assert (await store.get(request.context.operation_id)).extraction_progress[
            "generation_attempts"
        ] == 12
        with pytest.raises(OperationConflictError, match="configuration changed"):
            await save(fingerprint="different")
        with pytest.raises(OperationConflictError, match="execution has changed"):
            await save(execution_attempt=0)
        with pytest.raises(OperationConflictError, match="identity"):
            await save("outside-task", good)
        await store.fail(
            request.context.operation_id,
            code="cancelled",
            message="cancelled",
            retryable=True,
            owner_id=request.context.owner_id,
            execution_attempt=execution.state.attempts,
        )
        with pytest.raises(ResourceBusyError):
            await save("c0", good)


@pytest.mark.parametrize("action", ["freeze", "vectors", "advance"])
@pytest.mark.parametrize(
    "changed",
    [
        {"owner_id": "worker-2", "attempts": 2},
        {"fence_token": 2},
        {"status": "succeeded", "checkpoint": "ready", "lease_expires_at": None},
    ],
)
async def test_reuse_transaction_rejects_takeover_after_stale_read(
    tmp_path, monkeypatch, action, changed
):
    from aimlab.sag.operations import SourceReuseOptions

    request = _request().model_copy(
        update={
            "source": TextSource(
                text="durable payload",
                descriptor=SourceDescriptor(
                    data_source_id=DS_ID,
                    source_id=SOURCE_ID,
                    source_type="article",
                    external_id="doc",
                ),
            ),
            "reuse_options": SourceReuseOptions(
                logical_source_id="doc", reference_time=datetime(2026, 10, 5, tzinfo=UTC)
            ),
        }
    )
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await store.begin_process(request)
        claimed = await store.claim(request)
        await store.checkpoint(request, OperationCheckpoint.PARSED, {}, execution_attempt=1)
        await store.checkpoint(request, OperationCheckpoint.CHUNKED, {}, execution_attempt=1)
        if action != "freeze":
            await store.freeze_reuse_baseline(request, execution_attempt=claimed.state.attempts)
        stale_read = asyncio.Event()
        taken_over = asyncio.Event()

        async def pause(_session, _row, _owner):
            stale_read.set()
            await taken_over.wait()

        monkeypatch.setattr(store, "_assert_owner_and_fence", pause)
        if action == "freeze":
            task = asyncio.create_task(store.freeze_reuse_baseline(request, execution_attempt=1))
        elif action == "vectors":
            task = asyncio.create_task(
                store.save_reuse_vectors(
                    request,
                    execution_attempt=1,
                    checkpoint=OperationCheckpoint.CHUNKED,
                    entries={
                        "field": {
                            "key": "a" * 64,
                            "values": [1.0, 2.0],
                            "dimensions": 2,
                            "origin": "generated",
                        }
                    },
                )
            )
        else:
            task = asyncio.create_task(
                store.checkpoint(
                    request, OperationCheckpoint.INDEXED, {"new": "stale"}, execution_attempt=1
                )
            )
        await stale_read.wait()
        async with engine._session_factory() as session:
            await session.execute(
                update(SAGOperation)
                .where(SAGOperation.operation_id == request.context.operation_id)
                .values(**changed)
            )
            await session.commit()
        taken_over.set()
        with pytest.raises((ResourceBusyError, OperationConflictError)):
            await task
        async with engine._session_factory() as session:
            row = await session.get(SAGOperation, request.context.operation_id)
            assert row.work_payload.get("new") is None
            assert not row.work_payload.get("reuse_state", {}).get("vectors")
            for name, value in changed.items():
                assert getattr(row, name) == value


async def test_reuse_checkpoint_checks_live_fence_after_stale_read(tmp_path, monkeypatch):
    from aimlab.sag.db import SAGFence
    from aimlab.sag.operations import SourceReuseOptions

    request = _request().model_copy(
        update={
            "source": TextSource(
                text="payload",
                descriptor=SourceDescriptor(
                    data_source_id=DS_ID,
                    source_id=SOURCE_ID,
                    source_type="article",
                    external_id="doc",
                ),
            ),
            "reuse_options": SourceReuseOptions(
                logical_source_id="doc", reference_time=datetime(2026, 10, 5, tzinfo=UTC)
            ),
        }
    )
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await store.begin_process(request)
        claimed = await store.claim(request)
        await store.checkpoint(request, OperationCheckpoint.PARSED, {}, execution_attempt=1)
        await store.checkpoint(request, OperationCheckpoint.CHUNKED, {}, execution_attempt=1)
        read = asyncio.Event()
        changed = asyncio.Event()

        async def pause(*_):
            read.set()
            await changed.wait()

        monkeypatch.setattr(store, "_assert_owner_and_fence", pause)
        task = asyncio.create_task(
            store.freeze_reuse_baseline(request, execution_attempt=claimed.state.attempts)
        )
        await read.wait()
        async with engine._session_factory() as session:
            await session.execute(
                update(SAGFence)
                .where(SAGFence.fence_scope == DS_ID)
                .values(fence_token=2, operation_id="new-operation")
            )
            await session.commit()
        changed.set()
        with pytest.raises(ResourceBusyError):
            await task
        async with engine._session_factory() as session:
            row = await session.get(SAGOperation, request.context.operation_id)
            assert "reuse_state" not in row.work_payload


@pytest.mark.parametrize("reuse", [True, False])
async def test_same_owner_previous_attempt_cannot_advance_or_fail_current_attempt(tmp_path, reuse):
    from aimlab.sag.operations import SourceReuseOptions

    request = _request().model_copy(
        update={
            "source": TextSource(
                text="payload",
                descriptor=SourceDescriptor(
                    data_source_id=DS_ID,
                    source_id=SOURCE_ID,
                    source_type="article",
                    external_id="doc",
                ),
            ),
            "reuse_options": SourceReuseOptions(
                logical_source_id="doc", reference_time=datetime(2026, 10, 5, tzinfo=UTC)
            ),
        }
    )
    if not reuse:
        request = _request()
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await store.begin_process(request)
        await store.claim(request)
        async with engine._session_factory() as session:
            await session.execute(
                update(SAGOperation)
                .where(SAGOperation.operation_id == request.context.operation_id)
                .values(lease_expires_at=await database_utcnow(session) - timedelta(seconds=1))
            )
            await session.commit()
        assert (await store.claim(request)).state.attempts == 2
        await store.checkpoint(request, OperationCheckpoint.PARSED, {}, execution_attempt=2)
        await store.checkpoint(
            request, OperationCheckpoint.CHUNKED, {"new": "attempt"}, execution_attempt=2
        )
        with pytest.raises(ResourceBusyError):
            await engine._advance_process_operation(request, execution_attempt=1)
        with pytest.raises(OperationConflictError):
            await store.checkpoint(
                request, OperationCheckpoint.PARSED, {"old": "attempt"}, execution_attempt=1
            )
        with pytest.raises(OperationConflictError):
            await store.checkpoint(request, OperationCheckpoint.PARSED, {"old": "attempt"})
        with pytest.raises(ResourceBusyError):
            await store.heartbeat(request, execution_attempt=1)
        with pytest.raises(OperationConflictError):
            await store.heartbeat(request)
        with pytest.raises(OperationConflictError):
            await store.fail(
                request.context.operation_id,
                code="old",
                message="old attempt",
                retryable=True,
                owner_id=request.context.owner_id,
            )
        with pytest.raises(ResourceBusyError):
            await store.fail(
                request.context.operation_id,
                code="old",
                message="old attempt",
                retryable=True,
                owner_id=request.context.owner_id,
                execution_attempt=1,
            )
        current = await store.get(request.context.operation_id)
        assert current.status == "running" and current.attempts == 2

    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        saved = await engine._operations().execution(request.context.operation_id)
        assert saved.state.checkpoint == "chunked"
        assert saved.work_payload == {"new": "attempt"}


async def test_reuse_snapshot_current_foreign_artifact_is_explicit_corruption(tmp_path):
    from aimlab.sag._reuse_artifacts import ChunkReuseArtifact, validate_reuse_state

    artifact = ChunkReuseArtifact(
        data_source_id="foreign", logical_source_id="other", source_id="other", generation_id="g"
    ).model_dump(mode="json")
    state = {
        "version": 1,
        "logical_source_id": "doc",
        "baseline_source_id": "src",
        "baseline_generation_id": "g",
        "artifacts": {"a": artifact},
        "vectors": {},
        "budget_exhausted": False,
        "miss_reasons": {},
    }
    with pytest.raises(ValidationError, match="provenance"):
        validate_reuse_state(state, expected_data_source_id=DS_ID)


def _released_fixture() -> dict:
    return json.loads(
        (Path(__file__).parents[1] / "fixtures" / "durable_request_014.json").read_text()
    )


def test_default_request_keeps_released_serialization_and_identity() -> None:
    fixture = _released_fixture()
    request = ProcessSourceRequest.model_validate(fixture["request"])

    assert request.model_dump(mode="json") == fixture["request"]
    assert json.loads(request.model_dump_json()) == fixture["request"]
    assert request.context.model_dump(mode="json") == fixture["request"]["context"]
    assert _payload_digest(request) == fixture["payload_digest"]
    assert _generation_id(request) == fixture["generation_id"]


def test_input_isolation_is_explicit_and_binds_replay_identity() -> None:
    fixture = _released_fixture()
    context = OperationContext.model_validate(
        {**fixture["request"]["context"], "isolation": "input"}
    )
    request = ProcessSourceRequest.model_validate(
        {**fixture["request"], "context": context.model_dump(mode="json")}
    )

    assert request.context.isolation == "input"
    assert request.model_dump(mode="json")["context"]["isolation"] == "input"
    assert _payload_digest(request) != fixture["payload_digest"]


def test_explicit_none_keeps_released_request_identity() -> None:
    fixture = _released_fixture()
    request = ProcessSourceRequest.model_validate(
        {
            **fixture["request"],
            "context": {**fixture["request"]["context"], "isolation": None},
        }
    )

    assert request.model_dump(mode="json") == fixture["request"]
    assert _payload_digest(request) == fixture["payload_digest"]


async def test_existing_operation_cannot_change_isolation_mode(tmp_path) -> None:
    request = _request()
    async with DataEngine(_config(tmp_path), data_source_id=DS_ID) as engine:
        await engine._ensure_source()
        store = engine._operations()
        await store.begin_process(request)
        changed = request.model_copy(
            update={"context": request.context.model_copy(update={"isolation": "input"})}
        )
        with pytest.raises(OperationConflictError):
            await store.begin_process(changed)


@pytest.mark.parametrize("stage", ["accepted", "indexed", "ready"])
async def test_released_ledger_rows_replay_without_migration(tmp_path, stage):
    from datetime import datetime

    from sqlalchemy import DateTime

    from aimlab.sag.db import SAGFence, SAGOperation

    fixture = json.loads(
        (Path(__file__).parents[1] / "fixtures" / "durable_ledger_014.json").read_text()
    )
    request = ProcessSourceRequest.model_validate(_released_fixture()["request"])
    scenario = fixture["scenarios"][stage]
    async with DataEngine(_config(tmp_path), data_source_id=request.context.fence_scope) as engine:
        await engine._ensure_source()
        async with engine._session_factory() as session:
            for model, key in ((SAGFence, "fence"), (SAGOperation, "operation")):
                fields = dict(scenario[key])
                for column in model.__table__.columns:
                    if isinstance(column.type, DateTime) and fields[column.name] is not None:
                        fields[column.name] = datetime.fromisoformat(fields[column.name])
                session.add(model(**fields))
            await session.commit()
        store = engine._operations()
        replay = await store.begin_process(request)
        assert replay.generation_id == _released_fixture()["generation_id"]
        assert replay.checkpoint == stage
        if stage == "ready":
            assert replay.status == "succeeded"
            assert replay.result == {"released_result": True}
            assert await store.claim(request) is None
        else:
            recovered = await store.claim(request)
            assert recovered is not None
            assert recovered.state.checkpoint == stage
            if stage == "indexed":
                assert recovered.work_payload == {"released_saved_chunk": "chunk-1"}
