"""Exercise real, disposable loopback services without any model credentials."""

import asyncio
import os
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from input_isolation_models import local_models

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    EmbeddingConfig,
    LanceDBVectorConfig,
    LLMConfig,
    OceanBaseConnectionConfig,
    OceanBaseVectorConfig,
    RelationalConfig,
)
from aimlab.sag.core.adapters import Filter, VectorQuery, VectorRecord
from aimlab.sag.multimodal import ImageIndex
from aimlab.sag.operations import (
    DeleteDataSourceRequest,
    OperationContext,
    ProcessSourceRequest,
)
from aimlab.sag.pipeline import (
    ExtractionOptions,
    SearchOptions,
    SearchRequest,
    SearchScope,
    SourceDescriptor,
    TextSource,
)

pytestmark = pytest.mark.integration


async def _config(models, tmp_path):
    # An explicit backend must fail on missing configuration or unreachable services.
    backend = os.environ["SAG_CI_BACKEND"]
    sql = {
        "host": "127.0.0.1",
        "port": int(os.environ["SAG_CI_SQL_PORT"]),
        "user": os.environ["SAG_CI_SQL_USER"],
        "password": os.environ["SAG_CI_SQL_PASSWORD"],
        "database": os.environ["SAG_CI_SQL_DATABASE"],
    }
    if backend in {"postgres", "mysql"}:
        from elasticsearch import AsyncElasticsearch

        hosts = [f"http://127.0.0.1:{int(os.environ['SAG_CI_ES_PORT'])}"]
        # Even with unique namespaces, only provision the disposable CI cluster.
        async with AsyncElasticsearch(hosts, max_retries=0) as es:
            assert (await es.info())["cluster_name"] == "sag-ci-backend"
        vector = ElasticsearchVectorConfig(hosts=hosts, namespace="aim_vectors_" + uuid4().hex)
    elif backend in {"dm", "opengauss"}:
        vector = LanceDBVectorConfig(path=str(tmp_path / "lancedb"))
    elif backend == "oceanbase":
        vector = OceanBaseVectorConfig(connection=OceanBaseConnectionConfig(**sql))
    else:
        pytest.fail(f"unknown SAG_CI_BACKEND: {backend}")
    return EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path),
        relational=RelationalConfig(provider=backend, **sql),
        vector=vector,
        llm=LLMConfig(api_key="local", model="local", base_url=models.base_url, max_retries=0),
        embedding=EmbeddingConfig(
            api_key="local", model="local", base_url=models.base_url, schema_dimensions=32
        ),
    )


def _context(namespace, token):
    operation_id = str(uuid4())
    return OperationContext(
        operation_id=operation_id,
        idempotency_key=operation_id,
        request_digest=uuid4().hex + uuid4().hex,
        fence_scope=namespace,
        fence_token=token,
        owner_id="backend-test",
        isolation="input",
    )


@pytest.mark.skipif(
    os.getenv("SAG_CI_BACKEND") != "mysql", reason="MySQL repeatable-read regression"
)
async def test_mysql_first_inputs_share_a_single_manifest(tmp_path, monkeypatch):
    from sqlalchemy.ext.asyncio import AsyncSession

    from aimlab.sag.db import SAGOperation

    namespace = str(uuid4())
    with local_models() as models:
        config = await _config(models, tmp_path)
        engine = DataEngine(config, data_source_id=namespace)
        await engine.init_schema()
        async with engine:
            # Open both admission snapshots before either writer creates the manifest.
            barrier = asyncio.Barrier(2)
            readers = set()
            scalars = AsyncSession.scalars

            async def read_together(session, statement, *args, **kwargs):
                rows = await scalars(session, statement, *args, **kwargs)
                columns = getattr(statement, "column_descriptions", ())
                if len(readers) < 2 and columns and columns[0].get("entity") is SAGOperation:
                    readers.add(session)
                    await asyncio.wait_for(barrier.wait(), timeout=15)
                return rows

            monkeypatch.setattr(AsyncSession, "scalars", read_together)

            def submit():
                # Stop at claim so extraction and vector writes cannot affect the race.
                context = _context(namespace, 1).model_copy(
                    update={"deadline_at": datetime(2000, 1, 1, tzinfo=UTC)}
                )
                descriptor = SourceDescriptor(
                    data_source_id=namespace, source_id=str(uuid4()), source_type="text"
                )
                return engine.process_source(
                    ProcessSourceRequest(
                        context=context,
                        source=TextSource(text="First input", descriptor=descriptor),
                    )
                )

            results = await asyncio.gather(submit(), submit(), return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
                assert result.failure_code == "deadline_exceeded" and result.retryable
            assert len(readers) == 2 and results[0].source_id != results[1].source_id


@pytest.mark.skipif(
    os.getenv("SAG_CI_BACKEND") not in {"mysql", "postgres"}, reason="requires disposable ES"
)
@pytest.mark.parametrize("after_write", [False, True])
async def test_cancel_consecutive_extract_restores_es_vectors(tmp_path, monkeypatch, after_write):
    from contextlib import asynccontextmanager

    from elasticsearch import AsyncElasticsearch
    from sqlalchemy import select

    from aimlab.sag.db import EventEntity, SourceEvent
    from aimlab.sag.modules.extract.saver import EventSaver

    namespace = str(uuid4())
    tables = ("event_vectors_wide", "event_entity_vectors", "entity_vectors")
    options = ExtractionOptions(contract="minimal")

    @asynccontextmanager
    async def manual_refresh(vector):
        # Only this test's freshly provisioned indices use manual refresh.
        indices = [f"{vector.namespace}-{name}" for name in tables]
        async with AsyncElasticsearch(vector.hosts) as es:
            await es.indices.put_settings(index=indices, settings={"index.refresh_interval": "-1"})
            try:
                yield
            finally:
                await es.indices.put_settings(
                    index=indices, settings={"index.refresh_interval": None}
                )

    async def active_relation(engine):
        async with engine.resources.relational.session_factory()() as session:
            rows = await session.execute(
                select(SourceEvent.id, EventEntity.id, EventEntity.entity_id)
                .outerjoin(EventEntity, EventEntity.event_id == SourceEvent.id)
                .where(SourceEvent.data_source_id == namespace, SourceEvent.not_deleted())
            )
            return rows.one()

    with local_models() as models:
        config = await _config(models, tmp_path)
        engine = DataEngine(config, data_source_id=namespace)
        await engine.init_schema()
        async with manual_refresh(config.vector), engine:
            ref = await engine.ingest(
                "Acme Corporation completed the database migration.",
                descriptor=SourceDescriptor(
                    data_source_id=namespace, source_id=str(uuid4()), source_type="text"
                ),
            )
            # Observe the actual seed writes without refreshing them for a baseline read.
            vectors = {}
            upsert = engine.resources.vector.upsert

            async def record_first(collection, records):
                vectors.setdefault(collection, records[0].vectors)
                return await upsert(collection, records)

            monkeypatch.setattr(engine.resources.vector, "upsert", record_first)
            first = await engine.extract(ref, options)
            original = await active_relation(engine)
            assert original[0] == first.event_ids[0] and original[2] == first.entity_ids[0]
            if after_write:
                # Isolate cleanup of an unrefreshed replacement from capture of the first write.
                await engine.resources.vector.publish(tables)
            sync = EventSaver._sync_to_vector_store

            async def cancel_sync(*args, **kwargs):
                if after_write:
                    await sync(*args, **kwargs)
                else:
                    # The first write becomes visible after capture, before compensation.
                    await engine.resources.vector.publish(tables)
                asyncio.current_task().cancel()
                await asyncio.sleep(0)

            monkeypatch.setattr(EventSaver, "_sync_to_vector_store", cancel_sync)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.create_task(engine.extract(ref, options))

        async with DataEngine(config, data_source_id=namespace) as reopened:
            assert await active_relation(reopened) == original
            store = reopened.resources.vector
            await store.publish(tables)
            query = VectorQuery(
                filters=Filter.eq("data_source_id", namespace), include_vectors=True
            )
            for table, expected_id in zip(tables, original, strict=True):
                hits = await store.query(table, query)
                assert [hit.id for hit in hits] == [expected_id], table
                assert hits[0].vectors and hits[0].vectors == vectors[table]


async def _check_large_manifest(engine, namespace, event_ids):
    from dataclasses import replace

    from sqlalchemy import select

    from aimlab.sag.core.storage.repositories.search_scope import (
        ActiveGeneration,
        RepositorySearchScope,
        active_generation_vector_filter,
        apply_active_generation_scope,
        reset_active_generation_scope,
        resolve_active_generations,
        set_active_generation_scope,
        source_event_scope_predicate,
    )
    from aimlab.sag.db import SourceEvent

    async with engine.resources.relational.session_factory()() as session:
        scope = await resolve_active_generations(session, (namespace,))
        [published] = scope.generations
        alias = published.source_id.upper()
        assert not (
            await resolve_active_generations(session, (namespace,), (alias,))
        ).managed_sources
        extra = tuple(ActiveGeneration(namespace, str(i), f"g{i}") for i in range(12_000))
        other = ActiveGeneration(str(uuid4()), "0", "elsewhere")
        large = replace(
            scope,
            data_source_ids=(namespace, other.data_source_id),
            generations=scope.generations + extra + (other,),
            managed_sources=scope.managed_sources
            + tuple((item.data_source_id, item.source_id) for item in (*extra, other)),
        )
        token = set_active_generation_scope(large)
        try:
            query = apply_active_generation_scope(select(SourceEvent.id), SourceEvent)
            assert set(await session.scalars(query)) == set(event_ids)
            narrower = RepositorySearchScope(data_source_ids=(namespace,), source_ids=(alias,))
            denied = source_event_scope_predicate(select(SourceEvent.id), SourceEvent, narrower)
            assert not list(await session.scalars(denied))
        finally:
            reset_active_generation_scope(token)
    return active_generation_vector_filter(large)


async def _check_entity_name_tie(session, graph, namespace, event_id):
    from sqlalchemy import select

    from aimlab.sag.db.models import Entity, EventEntity

    # Same heat in two categories. Byte order must win even with a locale
    # that places lowercase first. The surrounding read session rolls back.
    type_id = await session.scalar(
        select(Entity.entity_type_id).where(Entity.data_source_id == namespace).limit(1)
    )
    for kind, name in (("part", "Valve_a"), ("label", "Valve_A")):
        key = str(uuid4())
        session.add(
            Entity(
                id=key,
                data_source_id=namespace,
                entity_type_id=type_id,
                type=kind,
                name=name,
                normalized_name=name.lower(),
            )
        )
        session.add(EventEntity(id=str(uuid4()), event_id=event_id, entity_id=key))
    await session.flush()
    rows = await graph.entities(limit=2, name="valve_a")
    assert [row.name for row in rows] == ["Valve_A", "Valve_a"]


async def _check_entity_batch(store, namespace):
    from unittest.mock import patch

    from aimlab.sag.core.storage.oceanbase_store import OceanBaseVectorStore
    from aimlab.sag.storage import batch_oceanbase_entity_queries

    # The fallback has the same results. Verify a successful grouped read.
    grouped = []
    original = OceanBaseVectorStore.entity_matches_by_source

    async def track(*args):
        rows = await original(*args)
        grouped.append(set(rows))
        return rows

    async def query(partition):
        return await store.query(
            "entity_vectors",
            VectorQuery(
                filters=Filter.one_of("data_source_id", [partition]),
                text="Acme Corporation",
                text_fields=("normalized_name^3", "name^2"),
                limit=1,
            ),
        )

    expected = await query(namespace)
    assert expected
    with (
        patch.object(OceanBaseVectorStore, "entity_matches_by_source", track),
        batch_oceanbase_entity_queries(concurrency=2),
    ):
        found, empty = await asyncio.gather(query(namespace), query(namespace + " "))
    assert grouped == [{namespace, namespace + " "}]
    assert found == expected and empty == []


async def test_provision_write_restart_search_delete(tmp_path):
    if not {"SAG_CI_BACKEND", "SAG_CI_SQL_PORT", "SAG_CI_ES_PORT"}.intersection(os.environ):
        pytest.skip("requires disposable backend services")
    namespace, source_id = str(uuid4()), "doc" + uuid4().hex
    request = ProcessSourceRequest(
        context=_context(namespace, 1),
        source=TextSource(
            text="Acme Corporation completed the database migration. 项目2026",
            descriptor=SourceDescriptor(
                data_source_id=namespace, source_id=source_id, source_type="text", title="Acme"
            ),
        ),
        extraction_options=ExtractionOptions(
            contract="minimal", enable_article_summary=False, enable_parent_summary=False
        ),
    )
    with local_models() as models:
        config = await _config(models, tmp_path)
        if config.relational.provider == "dm":
            from sqlalchemy.exc import DBAPIError

            from aimlab.sag.exceptions import StorageInitializationError
            from aimlab.sag.storage import create_relational_engine

            pool = create_relational_engine(
                config.relational.model_copy(update={"database": "wrong_schema"})
            )
            try:
                # The native driver can reject the schema during login, before
                # the dialect can check which schema the session resolved to.
                with pytest.raises((StorageInitializationError, DBAPIError)):
                    async with pool.connect():
                        pytest.fail("DM silently used a different schema")
            finally:
                await pool.dispose()
        engine = DataEngine(config, data_source_id=namespace)
        await engine.init_schema()
        async with engine:
            written = await engine.process_source(request)
            assert written.status == "succeeded", written.failure_message
            assert written.result["event_ref"]["event_ids"] and models.calls

        # start() validates the existing server schema without provisioning it again.
        async with DataEngine(config, data_source_id=namespace) as reopened:
            from aimlab.sag.readers.content import ContentQueries
            from aimlab.sag.readers.graph import GraphQueries

            async with reopened.resources.relational.session_factory()() as session:
                reader = ContentQueries(session, {namespace: (source_id,)})
                # The DM driver used to return no records through fetchmany.
                outline = await reader.section_headings(limit=None)
                assert [row.id for row in outline] == written.result["chunk_ref"]["chunk_ids"]
                [hit] = await reader.grep_with_locations("项目2026", limit=1)
                assert hit.id == outline[0].id
                assert not await reader.grep("项目2025", limit=1)
                assert not await ContentQueries(session, {namespace: ()}).section_headings(limit=2)
                evidence = await GraphQueries(session, {namespace: (source_id,)}).candidates(
                    chunks={namespace: [row.id for row in outline]},
                    events={},
                    limit=5,
                    per_chunk=1,
                )
                assert evidence and evidence[0].id in written.result["event_ref"]["event_ids"]
                graph = GraphQueries(session, {namespace: (source_id,)})
                assert not await graph.entities(limit=1, name="missing company")
                company = await graph.entities(limit=1, name="acme corporation")
                assert company and company[0].name == "Acme Corporation"
                if config.relational.provider == "opengauss":
                    await _check_entity_name_tie(session, graph, namespace, evidence[0].id)

            scope = SearchScope(data_source_ids=(namespace,), source_ids=(source_id,))
            result = await reopened.search(
                SearchRequest(
                    query="Acme database migration",
                    scope=scope,
                    options=SearchOptions(strategy="vector", return_type="chunk"),
                )
            )
            assert result.stats["strategy"]["resolved"] == "vector"
            assert [hit.id for hit in result.chunks] == written.result["chunk_ref"]["chunk_ids"]
            assert "Acme Corporation" in result.chunks[0].content
            filters = await _check_large_manifest(
                reopened, namespace, written.result["event_ref"]["event_ids"]
            )

            store = reopened.resources.vector
            lookup = VectorQuery(filters=Filter.eq("data_source_id", namespace), limit=1)
            [stored] = await store.query("source_chunks", lookup)
            # All IDs exist, but none of these combinations was published.
            crossed = [
                VectorRecord(
                    str(uuid4()),
                    {**stored.payload, "source_id": "0", "generation_id": generation},
                    {"content_vector": [1.0] * 32},
                )
                for generation in ("g1", "g16", "g256", "g4096", "elsewhere")
            ]
            assert (await store.upsert("source_chunks", crossed)).success_count == len(crossed)
            await store.publish(("source_chunks",))
            nearest = VectorQuery(
                filters=filters, vector=[1.0] * 32, vector_field="content_vector", limit=5
            )
            [match] = await store.query("source_chunks", nearest)
            assert stored.id and match.id == stored.id
            # Both CI deployments must have working full-text indexes after reopen.
            lexical = VectorQuery(filters=filters, text="migration", limit=5)
            [word] = await store.query("source_chunks", lexical)
            assert word.id == stored.id
            if config.relational.provider == "oceanbase":
                await _check_entity_batch(store, namespace)

            # Exercise the bound engine entry point as well as the image store.
            images = ImageIndex.open(config.vector)
            image = {
                "id": f"{source_id}:pump.png",
                "source_id": namespace,
                "document_id": source_id,
                "image_path": "pump.png",
                "image_url": "/images/pump.png?publication=active",
                "assets_dir": "doc.assets",
                "vector": [1.0, 0, 0, 0],
            }
            try:
                await asyncio.to_thread(images.merge, (namespace, source_id, "active"), 4, [image])
                assert not await reopened.search_images(image["vector"], publications=("old",))
                [hit] = await reopened.search_images(image["vector"], publications=("active",))
                assert (hit["source_id"], hit["id"]) == (namespace, image["id"])
            finally:
                await asyncio.to_thread(images.delete_source, namespace)

            deleted = await reopened.delete_data_source(
                DeleteDataSourceRequest(context=_context(namespace, 2), data_source_id=namespace)
            )
            assert deleted.status == "succeeded", deleted.failure_message
            # Logical visibility alone cannot establish that physical records are gone.
            tables = (
                "source_chunks",
                "event_vectors_wide",
                "event_entity_vectors",
                "entity_vectors",
            )
            await store.publish(tables)
            for table in tables:
                assert not await store.query(table, lookup), table
