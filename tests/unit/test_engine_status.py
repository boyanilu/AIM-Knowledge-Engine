from __future__ import annotations

import asyncio

import pytest
from sqlalchemy import create_engine

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.db.version import CURRENT_SCHEMA_VERSION
from aimlab.sag.exceptions import StorageModeMismatchError
from aimlab.sag.storage import inspect_existing_relations


def test_read_only_relation_inspection_reports_incomplete_and_incompatible_layouts() -> None:
    with create_engine("sqlite://").begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE sag_schema_meta (id INTEGER PRIMARY KEY, storage_mode VARCHAR(16) NOT NULL,"
            " schema_version INTEGER NOT NULL)"
        )
        connection.exec_driver_sql(
            "INSERT INTO sag_schema_meta VALUES (1, 'normal', ?)", (CURRENT_SCHEMA_VERSION - 1,)
        )
        connection.exec_driver_sql("PRAGMA query_only=ON")
        status = inspect_existing_relations(connection, storage_mode="normal")
        assert "article" in status.missing_tables
        assert any("schema_version" in diff for diff in status.schema_diffs)
        with pytest.raises(StorageModeMismatchError):
            inspect_existing_relations(connection, storage_mode="lite")


def _config(tmp_path) -> EngineConfig:
    return EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "sag"),
        llm=LLMConfig(api_key="local", model="local"),
        embedding=EmbeddingConfig(model="local", schema_dimensions=32),
    )


@pytest.mark.parametrize("request_dimensions", [None, 32])
async def test_capabilities_schema_and_health_are_machine_readable(
    tmp_path, monkeypatch, request_dimensions
) -> None:
    from aimlab.sag.core.storage import schema as schema_module

    configured_dimensions = []
    original_prepare = schema_module.prepare_vector_schema

    async def prepare(*args, **kwargs):
        configured_dimensions.append(kwargs["dimensions"])
        return await original_prepare(*args, **kwargs)

    monkeypatch.setattr(schema_module, "prepare_vector_schema", prepare)
    config = _config(tmp_path)
    config.embedding = EmbeddingConfig(
        model="local", schema_dimensions=32, request_dimensions=request_dimensions
    )
    engine = DataEngine(config)

    capabilities = engine.capabilities()
    assert capabilities.strict_processing is True
    assert capabilities.operation_replay is True
    assert capabilities.namespace_delete is True
    assert capabilities.bounded_maintenance is True
    assert "table_structure_versions" not in type(capabilities).model_fields
    assert capabilities.write_concurrency_scope == "namespace"
    assert (await engine.health()).state == "unavailable"

    async with engine:
        schema = await engine.schema_status()
        health = await engine.health(deep=True)

        assert schema.ready is True
        assert len(configured_dimensions) >= 3
        assert set(configured_dimensions) == {32}
        assert schema.actual_version == CURRENT_SCHEMA_VERSION
        assert schema.relation_diffs == ()
        assert health.state == "available"
        assert health.issues == ()
        assert health.storage_schema == schema
        assert health.pending_cleanup_sources == 0
        assert health.pending_cleanup_operations == 0
        assert health.expired_search_sessions == 0
        assert health.stale_operations == 0
        mutation_runtime = health.runtime["mutation"]
        assert set(mutation_runtime) == {"limit", "active", "waiting", "peak_active"}
        assert mutation_runtime["limit"] >= 1
        assert mutation_runtime["peak_active"] >= mutation_runtime["active"]


async def test_health_timeout_returns_unavailable_without_spawning_probe_storm(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aimlab.sag.engine as engine_module

    release_probe = asyncio.Event()

    monkeypatch.setattr(engine_module, "_HEALTH_PROBE_TIMEOUT_SECONDS", 0.01)
    async with DataEngine(_config(tmp_path)) as engine:
        original_probe_method = engine._probe_storage_health

        async def stubborn_probe(*, deep: bool):
            await release_probe.wait()
            return await original_probe_method(deep=deep)

        monkeypatch.setattr(engine, "_probe_storage_health", stubborn_probe)

        first = await asyncio.wait_for(engine.health(deep=True), timeout=0.2)
        assert first.state == "unavailable"
        assert [issue.code for issue in first.issues] == ["dependency_unavailable"]
        original_probe = engine._health_probe_task
        assert original_probe is not None
        assert not original_probe.done()

        second = await asyncio.wait_for(engine.health(deep=True), timeout=0.2)
        assert second.state == "unavailable"
        assert engine._health_probe_task is original_probe

        release_probe.set()
        await asyncio.wait_for(asyncio.shield(original_probe), timeout=1.0)
        monkeypatch.setattr(engine_module, "_HEALTH_PROBE_TIMEOUT_SECONDS", 5.0)
        await asyncio.sleep(0)
        assert (await engine.health(deep=True)).state == "available"


async def test_close_waits_for_inflight_health_probe_to_stop(tmp_path) -> None:
    engine = DataEngine(_config(tmp_path))
    await engine.start()

    probe_started = asyncio.Event()
    probe_stopped = asyncio.Event()

    async def inflight_probe() -> None:
        probe_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            probe_stopped.set()

    probe = asyncio.create_task(inflight_probe())
    engine._health_probe_task = probe
    await probe_started.wait()

    await engine.aclose()

    assert probe.cancelled()
    assert probe_stopped.is_set()
    assert engine._health_probe_task is None
