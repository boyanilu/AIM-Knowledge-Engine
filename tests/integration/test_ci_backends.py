"""Exercise real, disposable loopback services without any model credentials."""

import asyncio
import os
from uuid import uuid4

import pytest
from input_isolation_models import local_models

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    EmbeddingConfig,
    LLMConfig,
    OceanBaseConnectionConfig,
    OceanBaseVectorConfig,
    RelationalConfig,
)
from aimlab.sag.core.adapters import Filter, VectorQuery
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


async def test_provision_write_restart_search_delete(tmp_path):
    if not {"SAG_CI_BACKEND", "SAG_CI_SQL_PORT", "SAG_CI_ES_PORT"}.intersection(os.environ):
        pytest.skip("requires disposable backend services")
    namespace, source_id = str(uuid4()), str(uuid4())
    request = ProcessSourceRequest(
        context=_context(namespace, 1),
        source=TextSource(
            text="Acme Corporation completed the database migration.",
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
        engine = DataEngine(config, data_source_id=namespace)
        await engine.init_schema()
        async with engine:
            written = await engine.process_source(request)
            assert written.status == "succeeded", written.failure_message
            assert written.result["event_ref"]["event_ids"] and models.calls

        # start() validates the existing server schema without provisioning it again.
        async with DataEngine(config, data_source_id=namespace) as reopened:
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

            store = reopened.resources.vector
            filters = Filter.eq("data_source_id", namespace)
            lookup = VectorQuery(filters=filters, limit=1)
            nearest = VectorQuery(
                filters=filters, vector=[1.0] * 32, vector_field="content_vector", limit=1
            )
            [stored] = await store.query("source_chunks", lookup)
            [match] = await store.query("source_chunks", nearest)
            assert stored.id and match.id == stored.id
            # Both CI deployments must have working full-text indexes after reopen.
            lexical = VectorQuery(filters=filters, text="migration", limit=1)
            [word] = await store.query("source_chunks", lexical)
            assert word.id == stored.id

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
