"""Production storage qualification with deterministic AI and public SAG APIs."""

from __future__ import annotations

import asyncio
import hashlib
import multiprocessing
import os
import re
import socket
import subprocess
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from multiprocessing.connection import Connection
from time import perf_counter
from typing import Any, TypeVar
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
from elasticsearch import AsyncElasticsearch, AuthorizationException
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import create_async_engine

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    EmbeddingConfig,
    LLMConfig,
    RelationalConfig,
)
from aimlab.sag.exceptions import CursorExpiredError, OperationConflictError
from aimlab.sag.maintenance import MaintenancePolicy
from aimlab.sag.observability import EngineEvent, OperationEvent, OperationEventKind
from aimlab.sag.operations import (
    DeleteDataSourceRequest,
    DeleteSourceRequest,
    OperationCheckpoint,
    OperationContext,
    OperationResult,
    ProcessSourceRequest,
)
from aimlab.sag.pipeline import (
    ArticleSource,
    ChunkOptions,
    ChunkSetRef,
    ExtractionOptions,
    RankingOptions,
    SearchOptions,
    SearchRequest,
    SearchScope,
    SourceDescriptor,
    SourceType,
)
from aimlab.sag.queries import SearchPageRequest

pytestmark = pytest.mark.integration

_T = TypeVar("_T")
_SAG_VECTOR_INDICES = (
    "entity_vectors",
    "event_vectors_wide",
    "event_entity_vectors",
    "source_chunks",
)


def _reachable(url: str, timeout: float = 2.0) -> bool:
    parsed = urlsplit(url)
    try:
        with socket.create_connection(
            (parsed.hostname or "localhost", parsed.port or 80),
            timeout=timeout,
        ):
            return True
    except OSError:
        return False


def _required(name: str) -> str:
    value = os.getenv(name)
    if not value:
        pytest.skip(f"production storage integration is missing {name}")
    return value


def _docker_container(action: str, container_environment_name: str) -> None:
    if action not in {"pause", "unpause"}:
        raise ValueError(f"unsupported Docker container action: {action}")
    command = ["docker", action, _required(container_environment_name)]
    subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )


def _docker_exec(
    container_environment_name: str,
    command: list[str],
    *,
    input_text: str | None = None,
    timeout: float = 90.0,
) -> None:
    # Docker silently closes stdin by default, so psql can exit 0 without executing SQL.
    options = ["-i"] if input_text is not None else []
    try:
        subprocess.run(
            ["docker", "exec", *options, _required(container_environment_name), *command],
            check=True,
            capture_output=True,
            input=input_text,
            text=True,
            timeout=timeout,
        )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "no command output").strip()
        raise AssertionError(f"{command[0]} failed: {detail}") from exc


def _backup_postgres(backup_path: str) -> None:
    _docker_exec(
        "SAG_QUALIFICATION_POSTGRES_CONTAINER",
        [
            "pg_dump",
            "--username=postgres",
            "--dbname=zleap_sag",
            "--format=custom",
            "--no-owner",
            "--no-privileges",
            f"--file={backup_path}",
        ],
    )


def _restore_postgres(backup_path: str) -> None:
    reset_database = """
SELECT pg_terminate_backend(pid)
FROM pg_stat_activity
WHERE datname = 'zleap_sag' AND pid <> pg_backend_pid();
DROP DATABASE zleap_sag;
CREATE DATABASE zleap_sag
  OWNER zleap_sag_migrator
  ENCODING 'UTF8'
  TEMPLATE template0;
REVOKE ALL ON DATABASE zleap_sag FROM PUBLIC;
GRANT CONNECT ON DATABASE zleap_sag TO zleap_sag_runtime;
"""
    _docker_exec(
        "SAG_QUALIFICATION_POSTGRES_CONTAINER",
        [
            "psql",
            "--no-psqlrc",
            "--username=postgres",
            "--dbname=postgres",
            "--set=ON_ERROR_STOP=1",
        ],
        input_text=reset_database,
    )
    _docker_exec(
        "SAG_QUALIFICATION_POSTGRES_CONTAINER",
        [
            "pg_restore",
            "--username=postgres",
            "--dbname=zleap_sag",
            "--clean",
            "--if-exists",
            "--no-owner",
            "--no-privileges",
            "--role=zleap_sag_migrator",
            "--exit-on-error",
            backup_path,
        ],
    )
    runtime_grants = """
REVOKE CREATE ON SCHEMA public FROM PUBLIC, zleap_sag_runtime;
GRANT USAGE ON SCHEMA public TO zleap_sag_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public
  TO zleap_sag_runtime;
GRANT USAGE, SELECT, UPDATE ON ALL SEQUENCES IN SCHEMA public
  TO zleap_sag_runtime;
ALTER DEFAULT PRIVILEGES FOR ROLE zleap_sag_migrator IN SCHEMA public
  GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO zleap_sag_runtime;
ALTER DEFAULT PRIVILEGES FOR ROLE zleap_sag_migrator IN SCHEMA public
  GRANT USAGE, SELECT, UPDATE ON SEQUENCES TO zleap_sag_runtime;
"""
    _docker_exec(
        "SAG_QUALIFICATION_POSTGRES_CONTAINER",
        [
            "psql",
            "--no-psqlrc",
            "--username=postgres",
            "--dbname=zleap_sag",
            "--set=ON_ERROR_STOP=1",
        ],
        input_text=runtime_grants,
    )


async def _wait_until_reachable(url: str, *, timeout: float = 30.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if await asyncio.to_thread(_reachable, url, 1.0):
            return
        await asyncio.sleep(0.25)
    raise AssertionError(f"dependency did not become reachable within {timeout}s")


async def _wait_until_healthy(engine: DataEngine, *, timeout: float = 45.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    last_state = "unknown"
    while asyncio.get_running_loop().time() < deadline:
        try:
            health = await asyncio.wait_for(engine.health(deep=True), timeout=15.0)
            last_state = str(health.state)
            if health.state == "available":
                return
        except (TimeoutError, OSError):
            last_state = "probe_error"
        await asyncio.sleep(0.25)
    raise AssertionError(f"SAG health did not recover within {timeout}s; last_state={last_state}")


def _vector(text_value: str, dimensions: int) -> list[float]:
    digest = hashlib.sha256(text_value.encode("utf-8")).digest()
    return [0.1 + digest[index % len(digest)] / 255 for index in range(dimensions)]


async def _timed(awaitable: Awaitable[_T]) -> tuple[_T, float]:
    started_at = perf_counter()
    return await awaitable, perf_counter() - started_at


def _percentile(samples: list[float], quantile: float) -> float:
    ordered = sorted(samples)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + ((ordered[upper] - ordered[lower]) * fraction)


def _record_latency(
    record_property: Callable[[str, object], None],
    prefix: str,
    samples: list[float],
) -> None:
    assert samples
    for name, quantile in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99)):
        _record_metric(
            record_property,
            f"{prefix}_{name}_ms",
            round(_percentile(samples, quantile) * 1000, 3),
        )


def _record_metric(
    record_property: Callable[[str, object], None],
    name: str,
    value: object,
) -> None:
    record_property(name, value)
    print(f"SAG_QUALIFICATION_METRIC {name}={value}")


class _DeterministicEmbeddingClient:
    def __init__(self) -> None:
        self._dimensions = int(_required("SAG_TEST_EMBEDDING_DIMENSIONS"))

    async def generate(self, value: str) -> list[float]:
        return _vector(value, self._dimensions)

    async def batch_generate(self, values: list[str]) -> list[list[float]]:
        return [_vector(value, self._dimensions) for value in values]


async def _get_adapter_embedding(_self: object) -> _DeterministicEmbeddingClient:
    return _DeterministicEmbeddingClient()


async def _chat_with_schema(
    _self: object,
    messages: object,
    response_schema: object = None,
    **_kwargs: object,
) -> dict[str, object]:
    schema = response_schema if isinstance(response_schema, dict) else {}
    required = schema.get("required") or ()
    if "named_entities" in required:
        return {"named_entities": ["Acme"]}
    if "useful_relations" in required:
        rendered = "\n".join(
            str(getattr(message, "content", message)) for message in messages if message is not None
        )
        indexes = sorted({int(value) for value in re.findall(r"\[(\d+)\]", rendered)})
        properties = schema.get("properties") or {}
        relation_schema = properties.get("useful_relations") or {}
        max_items = int(relation_schema.get("maxItems") or len(indexes))
        response: dict[str, object] = {
            "useful_relations": [f"[{index}]" for index in indexes[:max_items]]
        }
        if "thought_process" in required:
            response["thought_process"] = "deterministic qualification ranking"
        return response
    return {
        "type": "response",
        "data": {
            "items": [
                {
                    "title": "Acme production fact",
                    "content": (
                        "Acme production fact confirms concurrent search and deletion are bounded."
                    ),
                    "entities": [
                        {
                            "type": "organization",
                            "name": "Acme",
                            "description": "Production knowledge engine team",
                        }
                    ],
                    "is_valid": True,
                }
            ]
        },
    }


def _install_deterministic_ai(
    set_attribute: Callable[[object, str, object], None],
) -> None:
    from aimlab.sag.core.adapters.defaults import OpenAIEmbeddingAdapter
    from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient

    set_attribute(OpenAIEmbeddingAdapter, "_get", _get_adapter_embedding)
    set_attribute(BaseLLMClient, "chat_with_schema", _chat_with_schema)
    set_attribute(LLMRetryClient, "chat_with_schema", _chat_with_schema)


@pytest.fixture
def deterministic_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_deterministic_ai(monkeypatch.setattr)


def _config(
    *,
    postgres_url_name: str = "SAG_TEST_POSTGRES_URL",
    elasticsearch_username_name: str = "SAG_TEST_ELASTICSEARCH_USERNAME",
    elasticsearch_password_name: str = "SAG_TEST_ELASTICSEARCH_PASSWORD",
) -> EngineConfig:
    postgres_url_value = _required(postgres_url_name)
    postgres_url = urlsplit(postgres_url_value)
    elasticsearch_url = _required("SAG_TEST_ELASTICSEARCH_URL")
    if not _reachable(postgres_url_value) or not _reachable(elasticsearch_url):
        pytest.skip("production PostgreSQL or Elasticsearch is not reachable")
    return EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(
            provider="postgres",
            host=postgres_url.hostname or "localhost",
            port=postgres_url.port or 5432,
            user=postgres_url.username or "zleap_sag_runtime",
            password=postgres_url.password or "",
            database=postgres_url.path.removeprefix("/") or "zleap_sag",
            pool_size=2,
            max_overflow=2,
            connect_timeout=5,
            command_timeout=3,
            pool_timeout=5,
        ),
        vector=ElasticsearchVectorConfig(
            hosts=[elasticsearch_url],
            username=_required(elasticsearch_username_name),
            password=_required(elasticsearch_password_name),
            timeout=10,
            max_connections=10,
            max_retries=1,
        ),
        llm=LLMConfig(api_key="deterministic-test", model="deterministic-test"),
        embedding=EmbeddingConfig(
            api_key="deterministic-test",
            model="deterministic-test",
            schema_dimensions=int(_required("SAG_TEST_EMBEDDING_DIMENSIONS")),
        ),
    )


def _postgres_async_url(environment_name: str) -> str:
    return urlsplit(_required(environment_name))._replace(scheme="postgresql+asyncpg").geturl()


@pytest.fixture
async def provisioned_storage() -> None:
    """Create the real schema through the public migrator path, then grant runtime DML."""
    migrator_config = _config(
        postgres_url_name="SAG_TEST_POSTGRES_MIGRATOR_URL",
        elasticsearch_username_name="SAG_TEST_ELASTICSEARCH_MIGRATOR_USERNAME",
        elasticsearch_password_name="SAG_TEST_ELASTICSEARCH_MIGRATOR_PASSWORD",
    )
    await DataEngine(
        migrator_config,
        data_source_id="qualification-migration",
    ).init_schema()

    grant_engine = create_async_engine(_postgres_async_url("SAG_TEST_POSTGRES_MIGRATOR_URL"))
    try:
        async with grant_engine.begin() as connection:
            for statement in (
                "REVOKE CREATE ON SCHEMA public FROM PUBLIC, zleap_sag_runtime",
                "GRANT USAGE ON SCHEMA public TO zleap_sag_runtime",
                "GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public "
                "TO zleap_sag_runtime",
                "GRANT USAGE, SELECT, UPDATE ON ALL SEQUENCES IN SCHEMA public "
                "TO zleap_sag_runtime",
                "ALTER DEFAULT PRIVILEGES FOR ROLE zleap_sag_migrator IN SCHEMA public "
                "GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO zleap_sag_runtime",
                "ALTER DEFAULT PRIVILEGES FOR ROLE zleap_sag_migrator IN SCHEMA public "
                "GRANT USAGE, SELECT, UPDATE ON SEQUENCES TO zleap_sag_runtime",
            ):
                await connection.execute(text(statement))
    finally:
        await grant_engine.dispose()


async def _expire_operation_lease(operation_id: str) -> None:
    engine = create_async_engine(_postgres_async_url("SAG_TEST_POSTGRES_MIGRATOR_URL"))
    try:
        async with engine.begin() as connection:
            result = await connection.execute(
                text(
                    "UPDATE sag_operation "
                    "SET lease_expires_at = CURRENT_TIMESTAMP - INTERVAL '1 second' "
                    "WHERE operation_id = :operation_id AND status = 'running'"
                ),
                {"operation_id": operation_id},
            )
            assert result.rowcount == 1
    finally:
        await engine.dispose()


def _context(namespace_id: str, operation_id: str, fence_token: int) -> OperationContext:
    return OperationContext(
        operation_id=operation_id,
        idempotency_key=f"idempotency-{operation_id}",
        request_digest=hashlib.sha256(operation_id.encode("utf-8")).hexdigest(),
        fence_scope=namespace_id,
        fence_token=fence_token,
        owner_id=f"owner-{operation_id}",
        lease_seconds=30,
        deadline_at=datetime.now(UTC) + timedelta(minutes=2),
    )


def _process_request(
    namespace_id: str,
    source_id: str,
    *,
    marker: str = "baseline-version",
    operation_name: str | None = None,
    fence_token: int = 1,
) -> ProcessSourceRequest:
    content = "\n\n".join(
        f"# Section {index}\n"
        f"Acme production fact {index} [{marker}]: concurrent search and deletion are bounded."
        for index in range(12)
    )
    operation_id = operation_name or f"process-{namespace_id}"
    return ProcessSourceRequest(
        context=_context(namespace_id, operation_id, fence_token),
        source=ArticleSource(
            content=content,
            descriptor=SourceDescriptor(
                data_source_id=namespace_id,
                source_id=source_id,
                source_type=SourceType.ARTICLE,
                title=f"Production {namespace_id}",
            ),
        ),
        chunk_options=ChunkOptions(strategy="heading_strict", max_tokens=64),
        extraction_options=ExtractionOptions(contract="minimal"),
    )


def _checkpoint_crash_worker(
    request_payload: dict[str, Any],
    target_checkpoint: str,
    checkpoint_sender: Connection,
) -> None:
    _install_deterministic_ai(setattr)

    async def run() -> None:
        request = ProcessSourceRequest.model_validate(request_payload)

        async def stop_after_checkpoint(event: EngineEvent) -> None:
            if (
                isinstance(event, OperationEvent)
                and event.kind == OperationEventKind.CHECKPOINT
                and event.checkpoint == target_checkpoint
            ):
                checkpoint_sender.send(str(event.checkpoint))
                await asyncio.Event().wait()

        descriptor = request.source.descriptor
        assert descriptor is not None and descriptor.data_source_id is not None
        async with DataEngine(
            _config(),
            data_source_id=descriptor.data_source_id,
            observer=stop_after_checkpoint,
        ) as engine:
            await engine.process_source(request)

    try:
        asyncio.run(run())
    finally:
        checkpoint_sender.close()


async def test_postgres_elasticsearch_complete_public_lifecycle(
    deterministic_ai: None,
    provisioned_storage: None,
    record_property: Callable[[str, object], None],
) -> None:
    del deterministic_ai, provisioned_storage
    config = _config()
    run_id = uuid4().hex[:12]
    namespace_a = f"production-namespace-a-{run_id}"
    namespace_b = f"production-namespace-b-{run_id}"
    source_a = f"production-source-a-{run_id}"
    source_b = f"production-source-b-{run_id}"
    request_a = _process_request(namespace_a, source_a)
    request_b = _process_request(namespace_b, source_b)

    async with (
        DataEngine(config, data_source_id=namespace_a) as engine_a,
        DataEngine(config, data_source_id=namespace_a) as engine_a_peer,
        DataEngine(config, data_source_id=namespace_b) as engine_b,
    ):
        assert (await engine_a.health(deep=True)).state == "available"
        assert (await engine_a.schema_status()).ready

        replay_calls = tuple(
            _timed(
                (engine_a if index % 2 == 0 else engine_a_peer).process_source(
                    request_a.model_copy(
                        update={
                            "context": request_a.context.model_copy(
                                update={"owner_id": f"replay-owner-{index}-{run_id}"}
                            )
                        }
                    )
                )
            )
            for index in range(20)
        )
        write_started_at = perf_counter()
        concurrent_results = await asyncio.gather(
            *replay_calls,
            _timed(engine_b.process_source(request_b)),
        )
        write_elapsed = perf_counter() - write_started_at
        results_a = [result for result, _latency in concurrent_results[:-1]]
        replay_latencies = [latency for _result, latency in concurrent_results[:-1]]
        result_b, namespace_b_latency = concurrent_results[-1]

        assert {result.status for result in results_a} <= {"running", "succeeded"}
        final_a = await engine_a.process_source(
            request_a.model_copy(
                update={
                    "context": request_a.context.model_copy(
                        update={"owner_id": f"terminal-replay-{run_id}"}
                    )
                }
            )
        )
        status_a = await engine_a_peer.get_operation_status(request_a.context.operation_id)
        assert status_a == final_a
        assert final_a.status == "succeeded" and final_a.attempts == 1
        assert result_b.status == "succeeded"
        assert await engine_b.get_operation_status(request_a.context.operation_id) is None
        assert await engine_a.get_operation_status(request_b.context.operation_id) is None
        assert await engine_b.get_operation_status(request_b.context.operation_id) == result_b
        _record_latency(record_property, "exact_replay", replay_latencies)
        _record_metric(
            record_property,
            "cross_namespace_write_elapsed_ms",
            round(write_elapsed * 1000, 3),
        )
        _record_metric(
            record_property,
            "cross_namespace_b_write_ms",
            round(namespace_b_latency * 1000, 3),
        )

        multi_request = SearchRequest(
            query="Acme production fact",
            scope=SearchScope(data_source_ids=(namespace_a, namespace_b)),
            options=SearchOptions(strategy="vector", top_k=100, return_type="chunk"),
        )
        multi_result = await engine_a.search(multi_request)
        assert {item.data_source_id for item in multi_result.chunks} == {
            namespace_a,
            namespace_b,
        }

        source_filtered = await engine_a_peer.search(
            multi_request.model_copy(
                update={
                    "scope": SearchScope(
                        data_source_ids=(namespace_a, namespace_b),
                        source_ids=(source_a,),
                        source_types=(SourceType.ARTICLE,),
                    )
                }
            )
        )
        assert source_filtered.chunks
        assert {item.data_source_id for item in source_filtered.chunks} == {namespace_a}
        assert {item.source_id for item in source_filtered.chunks} == {source_a}

        # Atomic selects five events by default. With identical facts all five
        # can belong to one namespace. Ask the deterministic ranker for both sets.
        assert final_a.result is not None and result_b.result is not None
        expected_events = {
            (namespace, event_id)
            for namespace, result in ((namespace_a, final_a.result), (namespace_b, result_b.result))
            for event_id in result["event_ref"]["event_ids"]
        }
        atomic_result = await engine_a.search(
            multi_request.model_copy(
                update={
                    "options": SearchOptions(
                        strategy="atomic",
                        top_k=100,
                        return_type="event",
                        ranking=RankingOptions(llm_select_top_n=len(expected_events)),
                    )
                }
            )
        )
        assert {(item.data_source_id, item.id) for item in atomic_result.events} == expected_events
        assert {item.data_source_id for item in atomic_result.events} == {namespace_a, namespace_b}

        production_rff_result = await engine_a.search(
            multi_request.model_copy(
                update={
                    "options": SearchOptions(
                        strategy="pruned_expand_rff",
                        top_k=100,
                        return_type="chunk",
                    )
                }
            )
        )
        assert production_rff_result.chunks
        assert {item.data_source_id for item in production_rff_result.chunks} == {
            namespace_a,
            namespace_b,
        }

        search_started_at = perf_counter()
        timed_searches = await asyncio.gather(
            *(
                _timed((engine_a if index % 2 == 0 else engine_a_peer).search(multi_request))
                for index in range(20)
            )
        )
        search_elapsed = perf_counter() - search_started_at
        search_latencies = [latency for _result, latency in timed_searches]
        assert all(
            {item.data_source_id for item in result.chunks} == {namespace_a, namespace_b}
            for result, _latency in timed_searches
        )
        _record_latency(record_property, "concurrent_search", search_latencies)
        _record_metric(
            record_property,
            "concurrent_search_throughput_per_second",
            round(20 / search_elapsed, 3),
        )

        scoped_request = multi_request.model_copy(
            update={"scope": SearchScope(data_source_ids=(namespace_a,))}
        )
        first_page = await engine_a.search_page(
            SearchPageRequest(request=scoped_request, page_size=2, ttl_seconds=60)
        )
        assert first_page.next_cursor is not None
        assert {item.data_source_id for item in first_page.result.chunks} == {namespace_a}
        second_page = await engine_a_peer.search_page(
            SearchPageRequest(
                cursor=first_page.next_cursor,
                cursor_request=scoped_request,
            )
        )
        assert {item.id for item in first_page.result.chunks}.isdisjoint(
            item.id for item in second_page.result.chunks
        )

        chunk_ref = ChunkSetRef.model_validate(final_a.result["chunk_ref"])
        chunk_id = chunk_ref.chunk_ids[0]
        assert await engine_a.read_chunk(source_a, chunk_id) is not None
        assert await engine_a.read_evidence(source_a, (chunk_id,))
        assert (await engine_a.read_outline(source_a)).total > 0
        graph = await engine_a.read_graph((source_a,))
        assert graph.total_events > 0 and graph.total_entities > 0

        deleted = await engine_a.delete_source(
            DeleteSourceRequest(
                context=_context(namespace_a, f"delete-source-a-{run_id}", 2),
                data_source_id=namespace_a,
                source_id=source_a,
            )
        )
        assert deleted.status == "succeeded"
        with pytest.raises(CursorExpiredError, match="scope changed"):
            await engine_a.search_page(
                SearchPageRequest(
                    cursor=first_page.next_cursor,
                    cursor_request=scoped_request,
                )
            )
        assert not (await engine_a.search(scoped_request)).chunks

        namespace_deleted = await engine_b.delete_data_source(
            DeleteDataSourceRequest(
                context=_context(namespace_b, f"delete-namespace-b-{run_id}", 2),
                data_source_id=namespace_b,
            )
        )
        assert namespace_deleted.status == "succeeded"
        assert not (
            await engine_a.search(
                multi_request.model_copy(
                    update={"scope": SearchScope(data_source_ids=(namespace_b,))}
                )
            )
        ).chunks

        maintenance = await engine_a.maintain(
            MaintenancePolicy(
                cleanup_source_limit=10,
                expired_search_session_limit=10,
                stale_operation_limit=10,
                terminal_operation_limit=10,
            )
        )
        assert maintenance.cleanup_sources_pending == 0
        assert maintenance.completed_at.tzinfo is not None

        health = await engine_a.health(deep=True)
        assert health.state == "available"
        assert health.pending_cleanup_sources == 0
        assert health.pending_cleanup_operations == 0
        for resource_name, snapshot in health.runtime.items():
            _record_metric(
                record_property,
                f"runtime_{resource_name}_active",
                snapshot["active"],
            )
            _record_metric(
                record_property,
                f"runtime_{resource_name}_waiting",
                snapshot["waiting"],
            )
            _record_metric(
                record_property,
                f"runtime_{resource_name}_peak_active",
                snapshot["peak_active"],
            )

        with pytest.raises(DBAPIError):
            async with engine_a._session_factory() as session:
                await session.execute(text("CREATE TABLE sag_runtime_must_not_create(id INT)"))

    client = AsyncElasticsearch(
        hosts=[_required("SAG_TEST_ELASTICSEARCH_URL")],
        basic_auth=(
            _required("SAG_TEST_ELASTICSEARCH_USERNAME"),
            _required("SAG_TEST_ELASTICSEARCH_PASSWORD"),
        ),
    )
    try:
        with pytest.raises(AuthorizationException):
            await client.indices.create(index="zleap_sag_runtime_must_not_create")
    finally:
        await client.close()


async def test_process_kill_after_every_durable_checkpoint_recovers_cleanly(
    deterministic_ai: None,
    provisioned_storage: None,
    record_property: Callable[[str, object], None],
) -> None:
    del deterministic_ai, provisioned_storage
    checkpoints = (
        OperationCheckpoint.PARSED,
        OperationCheckpoint.CHUNKED,
        OperationCheckpoint.INDEXED,
        OperationCheckpoint.EXTRACT_PREPARED,
        OperationCheckpoint.EXTRACTED,
        OperationCheckpoint.READY,
    )
    process_context = multiprocessing.get_context("spawn")
    checkpoint_codes = {
        OperationCheckpoint.PARSED: "p",
        OperationCheckpoint.CHUNKED: "c",
        OperationCheckpoint.INDEXED: "i",
        OperationCheckpoint.EXTRACT_PREPARED: "ep",
        OperationCheckpoint.EXTRACTED: "e",
        OperationCheckpoint.READY: "r",
    }

    for checkpoint in checkpoints:
        run_id = uuid4().hex[:10]
        checkpoint_code = checkpoint_codes[checkpoint]
        namespace_id = f"crash-{checkpoint_code}-{run_id}"
        source_id = f"source-{checkpoint_code}-{run_id}"
        initial_request = _process_request(
            namespace_id,
            source_id,
            marker="old-visible-generation",
            operation_name=f"initial-{checkpoint.value}-{run_id}",
            fence_token=1,
        )
        update_request = _process_request(
            namespace_id,
            source_id,
            marker="new-pending-generation",
            operation_name=f"update-{checkpoint.value}-{run_id}",
            fence_token=2,
        )
        update_request = update_request.model_copy(
            update={
                "context": update_request.context.model_copy(
                    update={"deadline_at": datetime.now(UTC) + timedelta(minutes=5)}
                )
            }
        )

        async with DataEngine(_config(), data_source_id=namespace_id) as engine:
            initial = await engine.process_source(initial_request)
            assert initial.status == "succeeded" and initial.attempts == 1, (
                f"checkpoint={checkpoint.value} initial={initial.model_dump(mode='json')}"
            )

            checkpoint_receiver, checkpoint_sender = process_context.Pipe(duplex=False)
            worker = process_context.Process(
                target=_checkpoint_crash_worker,
                args=(
                    update_request.model_dump(mode="json"),
                    checkpoint.value,
                    checkpoint_sender,
                ),
                name=f"sag-checkpoint-{checkpoint.value}",
            )
            started = False
            try:
                worker.start()
                started = True
                checkpoint_sender.close()
                reached = await asyncio.to_thread(checkpoint_receiver.poll, 45.0)
                assert reached, (
                    f"worker did not reach checkpoint={checkpoint.value}; "
                    f"exitcode={worker.exitcode}"
                )
                assert checkpoint_receiver.recv() == checkpoint.value
                worker.kill()
                await asyncio.to_thread(worker.join, 10.0)
                assert not worker.is_alive()
                assert worker.exitcode not in (None, 0)
            finally:
                if started and worker.is_alive():
                    worker.kill()
                    await asyncio.to_thread(worker.join, 10.0)
                checkpoint_receiver.close()
                checkpoint_sender.close()
                if started:
                    worker.close()

            current = await engine.get_operation_status(update_request.context.operation_id)
            assert current is not None
            assert current.checkpoint == checkpoint.value

            search_request = SearchRequest(
                query="Acme production fact",
                scope=SearchScope(data_source_ids=(namespace_id,)),
                options=SearchOptions(strategy="vector", top_k=100, return_type="chunk"),
            )
            visible_before_replay = await engine.search(search_request)
            assert visible_before_replay.chunks

            replay_request = update_request.model_copy(
                update={
                    "context": update_request.context.model_copy(
                        update={
                            "owner_id": f"recovery-{checkpoint.value}-{run_id}",
                            "deadline_at": datetime.now(UTC) + timedelta(minutes=5),
                        }
                    )
                }
            )
            if checkpoint is OperationCheckpoint.READY:
                assert current.status == "succeeded" and current.attempts == 1
                assert all(
                    "new-pending-generation" in (item.content or "")
                    for item in visible_before_replay.chunks
                )
                recovered = await engine.process_source(replay_request)
                assert recovered.status == "succeeded" and recovered.attempts == 1
            else:
                assert current.status == "running" and current.attempts == 1
                assert all(
                    "old-visible-generation" in (item.content or "")
                    for item in visible_before_replay.chunks
                )
                await _expire_operation_lease(update_request.context.operation_id)
                expired = await engine.get_operation_status(update_request.context.operation_id)
                assert expired is not None
                assert expired.status == "failed" and expired.retryable is True
                recovered = await engine.process_source(replay_request)
                assert recovered.status == "succeeded" and recovered.attempts == 2

            visible_after_replay = await engine.search(search_request)
            assert visible_after_replay.chunks, (
                f"checkpoint={checkpoint.value} recovered={recovered.model_dump(mode='json')}"
            )
            assert all(
                "new-pending-generation" in (item.content or "")
                for item in visible_after_replay.chunks
            )
            assert not any(
                "old-visible-generation" in (item.content or "")
                for item in visible_after_replay.chunks
            )

    _record_metric(record_property, "checkpoint_kill_cases", len(checkpoints))


async def test_provider_outages_are_bounded_and_recoverable(
    deterministic_ai: None,
    provisioned_storage: None,
    record_property: Callable[[str, object], None],
) -> None:
    """Exercise real storage outages and a model-provider failure at durable boundaries."""
    del deterministic_ai, provisioned_storage
    from aimlab.sag.exceptions import LLMTimeoutError

    run_id = uuid4().hex[:12]
    namespace_id = f"failure-{run_id}"
    source_id = f"source-{run_id}"
    config = _config()
    search_request = SearchRequest(
        query="Acme production fact",
        scope=SearchScope(data_source_ids=(namespace_id,)),
        options=SearchOptions(strategy="vector", top_k=100, return_type="chunk"),
    )

    async with DataEngine(config, data_source_id=namespace_id) as engine:
        initial_request = _process_request(
            namespace_id,
            source_id,
            marker="provider-old-visible",
            operation_name=f"initial-{run_id}",
            fence_token=1,
        )
        initial = await engine.process_source(initial_request)
        assert initial.status == "succeeded" and initial.attempts == 1

        elasticsearch_request = _process_request(
            namespace_id,
            source_id,
            marker="elasticsearch-recovered",
            operation_name=f"es-outage-{run_id}",
            fence_token=2,
        )
        elasticsearch_outage_started_at = perf_counter()
        await asyncio.to_thread(
            _docker_container,
            "pause",
            "SAG_QUALIFICATION_ELASTICSEARCH_CONTAINER",
        )
        try:
            elasticsearch_failed = await engine.process_source(elasticsearch_request)
            assert elasticsearch_failed.status == "failed"
            assert elasticsearch_failed.checkpoint == "chunked"
            assert elasticsearch_failed.retryable is True
            assert elasticsearch_failed.attempts == 1
            visible_during_outage = await engine.read_outline(source_id)
            assert visible_during_outage.total > 0
        finally:
            await asyncio.to_thread(
                _docker_container,
                "unpause",
                "SAG_QUALIFICATION_ELASTICSEARCH_CONTAINER",
            )

        await _wait_until_reachable(_required("SAG_TEST_ELASTICSEARCH_URL"))
        await _wait_until_healthy(engine)
        _record_metric(
            record_property,
            "elasticsearch_outage_to_healthy_ms",
            round((perf_counter() - elasticsearch_outage_started_at) * 1000, 3),
        )
        elasticsearch_replay = elasticsearch_request.model_copy(
            update={
                "context": elasticsearch_request.context.model_copy(
                    update={
                        "owner_id": f"es-recovery-{run_id}",
                        "deadline_at": datetime.now(UTC) + timedelta(minutes=2),
                    }
                )
            }
        )
        elasticsearch_recovered = await engine.process_source(elasticsearch_replay)
        assert elasticsearch_recovered.status == "succeeded"
        assert elasticsearch_recovered.attempts == 2
        visible_after_elasticsearch = await engine.search(search_request)
        assert visible_after_elasticsearch.chunks
        assert all(
            "elasticsearch-recovered" in (item.content or "")
            for item in visible_after_elasticsearch.chunks
        )

        postgres_outage_started_at = perf_counter()
        await asyncio.to_thread(
            _docker_container,
            "pause",
            "SAG_QUALIFICATION_POSTGRES_CONTAINER",
        )
        try:
            unavailable = await asyncio.wait_for(engine.health(deep=True), timeout=15.0)
            assert unavailable.state == "unavailable"
            assert any(issue.code == "dependency_unavailable" for issue in unavailable.issues)
        finally:
            await asyncio.to_thread(
                _docker_container,
                "unpause",
                "SAG_QUALIFICATION_POSTGRES_CONTAINER",
            )

        await _wait_until_reachable(_required("SAG_TEST_POSTGRES_URL"))
        await _wait_until_healthy(engine)
        _record_metric(
            record_property,
            "postgres_outage_to_healthy_ms",
            round((perf_counter() - postgres_outage_started_at) * 1000, 3),
        )

        model_request = _process_request(
            namespace_id,
            source_id,
            marker="model-recovered",
            operation_name=f"model-outage-{run_id}",
            fence_token=3,
        )
        with patch.object(
            engine._extract_adapter,
            "prepare_generation",
            autospec=True,
            side_effect=LLMTimeoutError("synthetic qualification timeout"),
        ) as prepare:
            model_failed = await engine.process_source(model_request)
        prepare.assert_awaited_once()
        assert model_failed.status == "failed"
        assert model_failed.checkpoint == "indexed"
        assert model_failed.failure_code == "dependency_unavailable"
        assert model_failed.failure_message == "dependency_unavailable: LLMTimeoutError"
        assert model_failed.retryable is True
        assert model_failed.attempts == 1

        model_replay = model_request.model_copy(
            update={
                "context": model_request.context.model_copy(
                    update={
                        "owner_id": f"model-recovery-{run_id}",
                        "deadline_at": datetime.now(UTC) + timedelta(minutes=2),
                    }
                )
            }
        )
        model_recovered = await engine.process_source(model_replay)
        assert model_recovered.status == "succeeded"
        assert model_recovered.attempts == 2
        visible_after_model = await engine.search(search_request)
        assert visible_after_model.chunks
        assert all("model-recovered" in (item.content or "") for item in visible_after_model.chunks)
        assert not any(
            "elasticsearch-recovered" in (item.content or "") for item in visible_after_model.chunks
        )

    _record_metric(record_property, "provider_outage_recovery_cases", 3)


async def _database_oid() -> int:
    engine = create_async_engine(_postgres_async_url("SAG_TEST_POSTGRES_URL"))
    try:
        async with engine.connect() as connection:
            result = await connection.execute(
                text("SELECT oid FROM pg_database WHERE datname = current_database()")
            )
            return int(result.scalar_one())
    finally:
        await engine.dispose()


async def test_coordinated_postgres_and_elasticsearch_backup_restores_public_state(
    deterministic_ai: None,
    provisioned_storage: None,
    record_property: Callable[[str, object], None],
) -> None:
    """Restore one quiesced PG dump and ES snapshot as an inseparable pair."""
    del deterministic_ai, provisioned_storage
    run_id = uuid4().hex[:12]
    namespace_id = f"backup-{run_id}"
    baseline_source_id = f"baseline-{run_id}"
    post_backup_source_id = f"post-backup-{run_id}"
    baseline_request = _process_request(
        namespace_id,
        baseline_source_id,
        marker="restored-backup-generation",
        operation_name=f"backup-baseline-{run_id}",
        fence_token=1,
    )
    post_backup_request = _process_request(
        namespace_id,
        post_backup_source_id,
        marker="must-not-survive-restore",
        operation_name=f"after-backup-{run_id}",
        fence_token=2,
    )
    config = _config()

    async with DataEngine(config, data_source_id=namespace_id) as engine:
        baseline = await engine.process_source(baseline_request)
        assert baseline.status == "succeeded" and baseline.attempts == 1
        assert (await engine.read_outline(baseline_source_id)).total > 0

    backup_path = f"/tmp/sag-qualification-{run_id}.dump"
    repository_name = f"sag-qualification-{run_id}"
    snapshot_name = f"snapshot-{run_id}"
    admin_client = AsyncElasticsearch(
        hosts=[_required("SAG_TEST_ELASTICSEARCH_URL")],
        basic_auth=(
            "elastic",
            _required("SAG_TEST_ELASTICSEARCH_ADMIN_PASSWORD"),
        ),
        request_timeout=30,
    )
    try:
        backup_started_at = perf_counter()
        await asyncio.to_thread(_backup_postgres, backup_path)
        await admin_client.snapshot.create_repository(
            name=repository_name,
            repository={
                "type": "fs",
                "settings": {
                    "location": repository_name,
                    "compress": True,
                },
            },
            verify=True,
        )
        snapshot_response = await admin_client.snapshot.create(
            repository=repository_name,
            snapshot=snapshot_name,
            indices=_SAG_VECTOR_INDICES,
            include_global_state=False,
            partial=False,
            wait_for_completion=True,
        )
        assert snapshot_response["snapshot"]["state"] == "SUCCESS"
        _record_metric(
            record_property,
            "coordinated_backup_ms",
            round((perf_counter() - backup_started_at) * 1000, 3),
        )

        async with DataEngine(config, data_source_id=namespace_id) as engine:
            post_backup = await engine.process_source(post_backup_request)
            assert post_backup.status == "succeeded" and post_backup.attempts == 1

        original_database = await _database_oid()
        restore_started_at = perf_counter()
        await admin_client.indices.delete(
            index=_SAG_VECTOR_INDICES,
            allow_no_indices=False,
            ignore_unavailable=False,
        )
        await asyncio.to_thread(_restore_postgres, backup_path)
        # pg_restore --clean can appear to work even when psql never ran the reset.
        assert await _database_oid() != original_database, "restore did not recreate the database"
        restore_response = await admin_client.snapshot.restore(
            repository=repository_name,
            snapshot=snapshot_name,
            indices=_SAG_VECTOR_INDICES,
            include_global_state=False,
            partial=False,
            wait_for_completion=True,
        )
        assert restore_response["snapshot"]["shards"]["failed"] == 0
        await admin_client.cluster.health(
            index=_SAG_VECTOR_INDICES,
            wait_for_status="yellow",
            wait_for_no_initializing_shards=True,
            timeout="30s",
        )
        _record_metric(
            record_property,
            "coordinated_restore_ms",
            round((perf_counter() - restore_started_at) * 1000, 3),
        )
    finally:
        await admin_client.close()

    async with DataEngine(config, data_source_id=namespace_id) as restored_engine:
        health = await restored_engine.health(deep=True)
        assert health.state == "available"
        restored_operation = await restored_engine.get_operation_status(
            baseline_request.context.operation_id
        )
        assert restored_operation is not None
        assert restored_operation.status == "succeeded"
        assert restored_operation.attempts == 1
        assert (
            await restored_engine.get_operation_status(post_backup_request.context.operation_id)
            is None
        )

        restored_search = await restored_engine.search(
            SearchRequest(
                query="Acme production fact",
                scope=SearchScope(
                    data_source_ids=(namespace_id,),
                    source_ids=(baseline_source_id,),
                ),
                options=SearchOptions(strategy="vector", top_k=100, return_type="chunk"),
            )
        )
        assert restored_search.chunks
        assert all(
            "restored-backup-generation" in (item.content or "") for item in restored_search.chunks
        )
        post_backup_search = await restored_engine.search(
            SearchRequest(
                query="Acme production fact",
                scope=SearchScope(
                    data_source_ids=(namespace_id,),
                    source_ids=(post_backup_source_id,),
                ),
                options=SearchOptions(strategy="vector", top_k=100, return_type="chunk"),
            )
        )
        assert not post_backup_search.chunks
        assert (await restored_engine.read_outline(baseline_source_id)).total > 0
        with pytest.raises(OperationConflictError, match="fence token"):
            await restored_engine.process_source(
                _process_request(
                    namespace_id,
                    f"stale-fence-{run_id}",
                    marker="must-be-rejected",
                    operation_name=f"stale-fence-{run_id}",
                    fence_token=1,
                )
            )

    _record_metric(record_property, "backup_restore_pairs_verified", 1)


async def test_sustained_concurrency_capacity_baseline(
    deterministic_ai: None,
    provisioned_storage: None,
    record_property: Callable[[str, object], None],
) -> None:
    """Measure a fixed local baseline without pretending it is a deployment SLA."""
    del deterministic_ai, provisioned_storage
    run_id = uuid4().hex[:12]
    base_config = _config()
    config = base_config.model_copy(
        update={
            "runtime_limits": base_config.runtime_limits.model_copy(
                update={"search_concurrency": 10}
            )
        }
    )
    namespace_ids = tuple(f"capacity-{index}-{run_id}" for index in range(8))

    async def seed(index: int, namespace_id: str) -> tuple[OperationResult, float]:
        request = _process_request(
            namespace_id,
            f"capacity-source-{index}-{run_id}",
            marker=f"capacity-seed-{index}",
            operation_name=f"capacity-write-{index}-{run_id}",
            fence_token=1,
        )
        async with DataEngine(config, data_source_id=namespace_id) as engine:
            return await _timed(engine.process_source(request))

    write_started_at = perf_counter()
    write_results = await asyncio.wait_for(
        asyncio.gather(
            *(seed(index, namespace_id) for index, namespace_id in enumerate(namespace_ids))
        ),
        timeout=120,
    )
    write_elapsed = perf_counter() - write_started_at
    write_latencies = [latency for _result, latency in write_results]
    assert all(result.status == "succeeded" for result, _latency in write_results)
    _record_latency(record_property, "capacity_concurrent_write", write_latencies)
    _record_metric(
        record_property,
        "capacity_concurrent_write_throughput_per_second",
        round(len(write_results) / write_elapsed, 3),
    )

    search_request = SearchRequest(
        query="Acme production fact",
        scope=SearchScope(data_source_ids=namespace_ids),
        options=SearchOptions(strategy="vector", top_k=100, return_type="chunk"),
    )
    search_latencies: list[float] = []
    search_started_at = perf_counter()
    async with DataEngine(config, data_source_id=namespace_ids[0]) as engine:
        for _wave in range(5):
            wave_results = await asyncio.wait_for(
                asyncio.gather(*(_timed(engine.search(search_request)) for _ in range(20))),
                timeout=60,
            )
            for result, latency in wave_results:
                assert result.chunks
                assert {item.data_source_id for item in result.chunks} == set(namespace_ids)
                search_latencies.append(latency)

        health = await engine.health(deep=True)
        assert health.state == "available"
        search_runtime = health.runtime["search"]
        assert search_runtime["active"] == 0
        assert search_runtime["waiting"] == 0
        assert search_runtime["peak_active"] == config.runtime_limits.search_concurrency
        for resource in health.runtime.values():
            assert resource["active"] == 0
            assert resource["waiting"] == 0

    search_elapsed = perf_counter() - search_started_at
    assert len(search_latencies) == 100
    _record_latency(record_property, "capacity_sustained_search", search_latencies)
    _record_metric(record_property, "capacity_sustained_search_requests", len(search_latencies))
    _record_metric(record_property, "capacity_sustained_search_failures", 0)
    _record_metric(
        record_property,
        "capacity_sustained_search_throughput_per_second",
        round(len(search_latencies) / search_elapsed, 3),
    )
    _record_metric(
        record_property,
        "capacity_search_peak_active",
        config.runtime_limits.search_concurrency,
    )
