"""A delivery that cannot execute must not disturb the owner of a durable range."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.exceptions import OperationConflictError, ResourceBusyError, StaleFenceError
from aimlab.sag.operations import DeleteDataSourceRequest, OperationContext, ProcessSourceRequest
from aimlab.sag.pipeline import ArticleSource, SourceDescriptor
from aimlab.sag.storage import partition_exists

SOURCE = "delivery"


def _context(operation="erase", *, token=1, isolation="input"):
    return OperationContext(
        operation_id=operation,
        idempotency_key=operation,
        request_digest="1" * 64,
        owner_id="worker",
        fence_scope=SOURCE,
        fence_token=token,
        isolation=isolation,
    )


def _process(context):
    return ProcessSourceRequest(
        context=context,
        source=ArticleSource(
            content="Local test document",
            descriptor=SourceDescriptor(
                data_source_id=SOURCE, source_id="doc", source_type="article"
            ),
        ),
    )


@pytest.fixture
async def engine(tmp_path):
    config = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "store"),
        llm=LLMConfig(api_key="local", model="local"),
        embedding=EmbeddingConfig(model="local", schema_dimensions=16),
    )
    async with DataEngine(config, data_source_id=SOURCE) as engine:
        yield engine


@pytest.mark.parametrize("isolation", [None, "input"])
async def test_expired_delivery_cannot_revoke_another_attempt(engine, isolation):
    store = engine._operations()
    context = _context(isolation=isolation)
    request = DeleteDataSourceRequest(data_source_id=SOURCE, context=context)
    await store.begin_delete_data_source(request)
    lease = await store.claim(request)
    assert lease is not None
    expired = request.model_copy(
        update={
            "context": context.model_copy(
                update={"owner_id": "late", "deadline_at": datetime.now(UTC) - timedelta(minutes=1)}
            )
        }
    )
    assert (await engine.delete_data_source(expired)).status == "running"
    # A claimant can also finish preflight before the other worker takes ownership.
    assert await store._claim_guarded(expired) is None
    assert await store.execution(context.operation_id) == lease


@pytest.mark.parametrize("stage", ["claim", "process_start", "delete_start", "table"])
async def test_cancelled_delivery_releases_lease_before_returning(engine, stage, monkeypatch):
    entered, resume = asyncio.Event(), asyncio.Event()
    context = _context(isolation=None if stage == "delete_start" else "input")
    deletion = DeleteDataSourceRequest(data_source_id=SOURCE, context=context)

    if stage == "claim":
        from sqlalchemy.ext.asyncio import AsyncSession

        await engine._operations().begin_delete_data_source(deletion)
        commit = AsyncSession.commit

        async def delayed_ack(session):
            await commit(session)
            entered.set()
            await resume.wait()

        monkeypatch.setattr(AsyncSession, "commit", delayed_ack)

    async def observe(event):
        if event.kind == "started" and stage in {"process_start", "delete_start"}:
            entered.set()
            await resume.wait()

    async def progress(_, receipt):
        if receipt is not None and receipt.position == 0 and stage == "table":
            entered.set()
            await resume.wait()

    engine._observer = observe
    task = asyncio.create_task(
        engine.process_source(_process(context))
        if stage == "process_start"
        else engine.delete_data_source(deletion, on_vector_progress=progress)
    )
    try:
        await asyncio.wait_for(entered.wait(), 15)
    finally:
        if not task.done():
            task.cancel()
        resume.set()
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()
    lease = await engine._operations().execution(context.operation_id)
    assert lease.state.status == "failed" and lease.state.retryable
    assert lease.state.failure_code == "cancelled"
    assert lease.owner_id is lease.lease_expires_at is None
    if stage != "process_start":
        result = await engine.delete_data_source(deletion)
        assert result.status == "succeeded" and result.attempts == 2


@pytest.mark.parametrize("completed", [False, True])
async def test_cancellation_while_stopping_heartbeat_keeps_receipt(engine, completed, monkeypatch):
    request = DeleteDataSourceRequest(data_source_id=SOURCE, context=_context())
    store = engine._operations()

    def cancel_on_exit():
        # The next yield is the heartbeat join, after the body has unwound.
        asyncio.get_running_loop().call_soon(asyncio.current_task().cancel)

    async def unavailable(*args, **kwargs):
        cancel_on_exit()
        raise ResourceBusyError("temporary outage")

    async def observe(event):
        if event.kind == "completed":
            cancel_on_exit()

    if completed:
        engine._observer = observe
    else:
        monkeypatch.setattr(store, "prepare_delete", unavailable)
    task = asyncio.create_task(engine.delete_data_source(request))
    with pytest.raises(asyncio.CancelledError):
        await task
    lease = await store.execution(request.context.operation_id)
    assert lease.owner_id is lease.lease_expires_at is None
    if completed:
        assert lease.state.status == "succeeded"
    else:
        assert lease.state.status == "failed" and lease.state.retryable
        assert lease.state.failure_code == "cancelled"


@pytest.mark.parametrize("isolation", [None, "input"])
@pytest.mark.parametrize("action", ["process_source", "delete_data_source"])
async def test_cancellation_preserves_inflight_failure(engine, isolation, action, monkeypatch):
    context = _context(isolation=isolation)
    store = engine._operations()
    entered, resume = asyncio.Event(), asyncio.Event()
    fail = store.fail

    async def unavailable(*args, **kwargs):
        raise ResourceBusyError("temporary outage")

    async def delayed_failure(*args, **kwargs):
        entered.set()
        await resume.wait()
        return await fail(*args, **kwargs)

    monkeypatch.setattr(store, "fail", delayed_failure)
    if action == "process_source":
        monkeypatch.setattr(engine, "_advance_process_operation", unavailable)
        request = _process(context)
    else:
        monkeypatch.setattr(store, "prepare_delete", unavailable)
        request = DeleteDataSourceRequest(data_source_id=SOURCE, context=context)
    submit = getattr(engine, action)
    task = asyncio.create_task(submit(request))
    try:
        await asyncio.wait_for(entered.wait(), 15)
    finally:
        task.cancel()
        resume.set()
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()
    lease = await store.execution(context.operation_id)
    assert lease.state.status == "failed" and lease.state.retryable
    assert lease.state.failure_code == "dependency_unavailable"
    assert lease.owner_id is lease.lease_expires_at is None
    retry = await submit(request)
    assert retry.attempts == 2 and retry.failure_code == "dependency_unavailable"


async def test_input_delete_supersedes_terminal_legacy_delete_for_provisioning(engine):
    await engine.ensure_data_source("before")

    async def reject(_, receipt):
        if receipt is not None:
            raise ValueError("permanent failure")

    for token, isolation in ((1, None), (2, "input")):
        request = DeleteDataSourceRequest(
            data_source_id=SOURCE, context=_context(f"d{token}", token=token, isolation=isolation)
        )
        failed = await engine.delete_data_source(request, on_vector_progress=reject)
        assert failed.status == "failed" and failed.retryable is False
        with pytest.raises(ResourceBusyError):
            await engine.ensure_data_source("premature")

    recovery = DeleteDataSourceRequest(data_source_id=SOURCE, context=_context("recover", token=3))
    assert (await engine.delete_data_source(recovery)).status == "succeeded"
    assert await engine.ensure_data_source("after") == SOURCE


@pytest.mark.parametrize("isolation", [None, "input"])
async def test_only_admitted_writers_recreate_a_retired_range(engine, isolation):
    sessions = engine.resources.relational.session_factory()
    await engine.ensure_data_source("first")
    store = engine._operations()
    prior = _process(_context("prior", isolation=isolation))
    await store.begin_process(prior)
    deletion = DeleteDataSourceRequest(
        data_source_id=SOURCE, context=_context(token=2, isolation=isolation)
    )
    await store.begin_delete_data_source(deletion)
    claim = await store.claim(deletion)
    kwargs = {"execution_attempt": claim.state.attempts}
    with pytest.raises(OperationConflictError):
        await store.prepare_delete(deletion)
    await store.prepare_delete(deletion, **kwargs)
    await store.mark_delete_vectors_complete(deletion, **kwargs)
    await store.delete_relations(deletion, **kwargs)
    assert not await partition_exists(sessions, SOURCE)

    with pytest.raises(ResourceBusyError):
        await engine.process_source(_process(_context("premature", token=3, isolation=isolation)))
    assert not await partition_exists(sessions, SOURCE)
    with pytest.raises(ResourceBusyError):
        await engine.ensure_data_source("premature")
    await store.complete_delete(deletion, **kwargs)
    with pytest.raises((StaleFenceError, OperationConflictError)):
        await engine.process_source(_process(_context("stale", isolation=isolation)))
    assert not await partition_exists(sessions, SOURCE)
    assert await engine.ensure_data_source("restored") == SOURCE
    assert (await engine.delete_data_source(deletion)).status == "succeeded"
    assert await partition_exists(sessions, SOURCE)
