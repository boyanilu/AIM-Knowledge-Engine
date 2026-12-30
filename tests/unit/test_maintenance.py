"""Bounded global maintenance and retention invariants."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select, update

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag._search_store import SearchSessionStore
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.core.storage.repositories.search_scope import ActiveGenerationScope
from aimlab.sag.db import SAGOperation, SAGSearchSession, SAGSourceManifest
from aimlab.sag.maintenance import MaintenancePolicy
from aimlab.sag.operations import OperationContext, ProcessSourceRequest
from aimlab.sag.pipeline import (
    SearchOptions,
    SearchRequest,
    SearchResult,
    SearchScope,
    SourceDescriptor,
    TextSource,
)

DATA_SOURCE_ID = "11111111-1111-1111-1111-111111111111"
SOURCE_ID = "22222222-2222-2222-2222-222222222222"


def _config(tmp_path) -> EngineConfig:
    return EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "sag"),
        llm=LLMConfig(api_key="local", model="local"),
        embedding=EmbeddingConfig(model="local", schema_dimensions=32),
    )


def _request(operation_id: str, fence_token: int) -> ProcessSourceRequest:
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id=operation_id,
            idempotency_key=f"idempotency-{operation_id}",
            request_digest=f"{fence_token:064x}",
            fence_scope=DATA_SOURCE_ID,
            fence_token=fence_token,
            owner_id=f"owner-{operation_id}",
            lease_seconds=30,
        ),
        source=TextSource(
            text="maintenance payload",
            descriptor=SourceDescriptor(
                data_source_id=DATA_SOURCE_ID,
                source_id=SOURCE_ID,
                source_type="article",
            ),
        ),
    )


async def test_maintenance_repairs_global_debt_without_deleting_operation_identity(
    tmp_path,
) -> None:
    config = _config(tmp_path)
    now = datetime.now(UTC).replace(tzinfo=None)
    first = _request("failed-operation", 1)
    second = _request("stale-operation", 2)

    async with DataEngine(config, data_source_id=DATA_SOURCE_ID) as writer:
        await writer._ensure_source()
        store = writer._operations()
        await store.begin_process(first)
        claim = await store.claim(first)
        assert claim is not None
        await store.fail(
            first.context.operation_id,
            code="request_rejected",
            message="request_rejected: ValueError",
            retryable=False,
            owner_id=first.context.owner_id,
            execution_attempt=claim.state.attempts,
        )
        await store.begin_process(second)
        assert await store.claim(second) is not None

        async with writer._session_factory() as session:
            session.add(
                SAGSourceManifest(
                    data_source_id=DATA_SOURCE_ID,
                    source_id=SOURCE_ID,
                    source_type="article",
                    active_generation_id="active-generation",
                    operation_id="ready-operation",
                    fence_scope=DATA_SOURCE_ID,
                    fence_token=2,
                    status="ready",
                    chunk_count=0,
                    event_count=0,
                    revision=1,
                    pending_cleanup_generations=["retired-generation"],
                    cleanup_required=True,
                    created_time=now,
                    updated_time=now,
                )
            )
            session.add(
                SAGSearchSession(
                    session_id="33333333-3333-3333-3333-333333333333",
                    request_digest="a" * 64,
                    cursor_key="b" * 64,
                    scope_digest="c" * 64,
                    data_source_ids=[DATA_SOURCE_ID],
                    source_ids=[],
                    revision_payload={DATA_SOURCE_ID: 1},
                    result_payload={"contract_version": "2.0", "chunks": [], "events": []},
                    result_kind="chunks",
                    total=0,
                    page_size=10,
                    expires_at=now - timedelta(seconds=1),
                    created_time=now - timedelta(minutes=10),
                    updated_time=now - timedelta(minutes=10),
                )
            )
            await session.execute(
                update(SAGOperation)
                .where(SAGOperation.operation_id == second.context.operation_id)
                .values(lease_expires_at=now - timedelta(seconds=1))
            )
            await session.commit()

        health = await writer.health()
        assert health.state == "degraded"
        assert health.pending_cleanup_sources == 1
        assert health.pending_cleanup_operations == 1
        assert health.expired_search_sessions == 1
        assert health.stale_operations == 1

    async with DataEngine(config, data_source_id="maintenance-runtime") as maintainer:
        result = await maintainer.maintain(
            MaintenancePolicy(
                cleanup_source_limit=10,
                expired_search_session_limit=10,
                stale_operation_limit=10,
            )
        )
        assert result.cleanup_sources_selected == 1
        assert result.cleanup_sources_completed == 1
        assert result.cleanup_sources_pending == 0
        assert result.expired_search_sessions_deleted == 1
        assert result.stale_operations_released == 1
        assert result.terminal_operations_deleted == 0
        assert result.has_more is False

        async with maintainer._session_factory() as session:
            manifest = await session.get(
                SAGSourceManifest,
                (DATA_SOURCE_ID, SOURCE_ID),
            )
            failed = await session.get(SAGOperation, first.context.operation_id)
            stale = await session.get(SAGOperation, second.context.operation_id)
            operation_count = await session.scalar(select(func.count(SAGOperation.operation_id)))
            search_session_count = await session.scalar(
                select(func.count(SAGSearchSession.session_id))
            )

        assert manifest is not None
        assert manifest.pending_cleanup_generations == []
        assert manifest.cleanup_required is False
        assert manifest.cleanup_error is None
        assert failed is not None and failed.cleanup_completed_at is not None
        assert failed.work_payload is None
        assert stale is not None and stale.status == "failed" and stale.retryable is True
        assert operation_count == 2
        assert search_session_count == 0

        old = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=31)
        async with maintainer._session_factory() as session:
            await session.execute(
                update(SAGOperation)
                .where(SAGOperation.operation_id == first.context.operation_id)
                .values(updated_time=old)
            )
            await session.execute(
                update(SAGOperation)
                .where(SAGOperation.operation_id == second.context.operation_id)
                .values(
                    status="succeeded",
                    retryable=None,
                    updated_time=old,
                )
            )
            await session.commit()

        retained = await maintainer.maintain(
            MaintenancePolicy(
                terminal_operation_retention_days=30,
                terminal_operation_limit=10,
            )
        )
        assert retained.terminal_operations_deleted == 1
        async with maintainer._session_factory() as session:
            superseded = await session.get(SAGOperation, first.context.operation_id)
            current_fence_owner = await session.get(SAGOperation, second.context.operation_id)
        assert superseded is None
        assert current_fence_owner is not None


async def test_maintenance_batches_expired_sessions_and_reports_more(tmp_path) -> None:
    config = _config(tmp_path)
    now = datetime.now(UTC).replace(tzinfo=None)
    async with DataEngine(config, data_source_id="maintenance-runtime") as engine:
        async with engine._session_factory() as session:
            for index in range(2):
                session.add(
                    SAGSearchSession(
                        session_id=f"44444444-4444-4444-8444-{index:012d}",
                        request_digest="a" * 64,
                        cursor_key="b" * 64,
                        scope_digest="c" * 64,
                        data_source_ids=[DATA_SOURCE_ID],
                        source_ids=[],
                        revision_payload={},
                        result_payload={
                            "contract_version": "2.0",
                            "chunks": [],
                            "events": [],
                        },
                        result_kind="chunks",
                        total=0,
                        page_size=10,
                        expires_at=now - timedelta(seconds=index + 1),
                        created_time=now,
                        updated_time=now,
                    )
                )
            await session.commit()

        policy = MaintenancePolicy(expired_search_session_limit=1)
        first = await engine.maintain(policy)
        second = await engine.maintain(policy)
        third = await engine.maintain(policy)

        assert first.expired_search_sessions_deleted == 1 and first.has_more is True
        assert second.expired_search_sessions_deleted == 1 and second.has_more is False
        assert third.expired_search_sessions_deleted == 0 and third.has_more is False


async def test_search_creation_leaves_expired_session_cleanup_bounded_to_maintenance(
    tmp_path,
) -> None:
    config = _config(tmp_path)
    now = datetime.now(UTC).replace(tzinfo=None)
    async with DataEngine(config, data_source_id="maintenance-runtime") as engine:
        async with engine._session_factory() as session:
            session.add(
                SAGSearchSession(
                    session_id="55555555-5555-4555-8555-555555555555",
                    request_digest="a" * 64,
                    cursor_key="b" * 64,
                    scope_digest="c" * 64,
                    data_source_ids=[DATA_SOURCE_ID],
                    source_ids=[],
                    revision_payload={},
                    result_payload={
                        "contract_version": "2.0",
                        "query": "expired",
                        "original_query": "expired",
                        "chunks": [],
                        "events": [],
                    },
                    result_kind="chunks",
                    total=0,
                    page_size=10,
                    expires_at=now - timedelta(seconds=1),
                    created_time=now,
                    updated_time=now,
                )
            )
            await session.commit()

        request = SearchRequest(
            query="bounded cleanup",
            scope=SearchScope(data_source_ids=(DATA_SOURCE_ID,)),
            options=SearchOptions(strategy="vector", return_type="chunk"),
        )
        await SearchSessionStore(engine._session_factory).create(
            request,
            SearchResult(query=request.query, original_query=request.query),
            page_size=10,
            ttl_seconds=60,
            visibility=ActiveGenerationScope(data_source_ids=(DATA_SOURCE_ID,)),
        )

        async with engine._session_factory() as session:
            session_count = await session.scalar(select(func.count(SAGSearchSession.session_id)))
        assert session_count == 2

        maintenance = await engine.maintain(MaintenancePolicy(expired_search_session_limit=1))
        assert maintenance.expired_search_sessions_deleted == 1


async def test_maintenance_records_cleanup_failure_and_recovers_next_pass(
    tmp_path,
    monkeypatch,
) -> None:
    config = _config(tmp_path)
    now = datetime.now(UTC).replace(tzinfo=None)
    async with DataEngine(config, data_source_id="maintenance-runtime") as engine:
        async with engine._session_factory() as session:
            session.add(
                SAGSourceManifest(
                    data_source_id=DATA_SOURCE_ID,
                    source_id=SOURCE_ID,
                    source_type="article",
                    active_generation_id="active-generation",
                    operation_id="ready-operation",
                    fence_scope=DATA_SOURCE_ID,
                    fence_token=1,
                    status="ready",
                    chunk_count=0,
                    event_count=0,
                    revision=1,
                    pending_cleanup_generations=["retired-generation"],
                    cleanup_required=True,
                    created_time=now,
                    updated_time=now,
                )
            )
            await session.commit()

        original = engine._cleanup_generation
        failures_remaining = 1

        async def fail_once(*args, **kwargs):
            nonlocal failures_remaining
            if failures_remaining:
                failures_remaining -= 1
                raise RuntimeError("simulated cleanup dependency outage")
            return await original(*args, **kwargs)

        monkeypatch.setattr(engine, "_cleanup_generation", fail_once)
        first = await engine.maintain(MaintenancePolicy(cleanup_source_limit=10))

        assert first.cleanup_sources_selected == 1
        assert first.cleanup_sources_pending == 1
        assert first.has_more is True
        async with engine._session_factory() as session:
            failed_manifest = await session.get(
                SAGSourceManifest,
                (DATA_SOURCE_ID, SOURCE_ID),
            )
        assert failed_manifest is not None
        assert failed_manifest.cleanup_required is True
        assert failed_manifest.cleanup_error == "generation cleanup failed: RuntimeError"

        recovered = await engine.maintain(MaintenancePolicy(cleanup_source_limit=10))

        assert recovered.cleanup_sources_selected == 1
        assert recovered.cleanup_sources_completed == 1
        assert recovered.cleanup_sources_pending == 0
        assert recovered.has_more is False
        async with engine._session_factory() as session:
            clean_manifest = await session.get(
                SAGSourceManifest,
                (DATA_SOURCE_ID, SOURCE_ID),
            )
        assert clean_manifest is not None
        assert clean_manifest.cleanup_required is False
        assert clean_manifest.cleanup_error is None
