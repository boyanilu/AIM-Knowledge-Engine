"""适配器层单测(免真机):registry 选择 / 注入 / 能力模型。"""

from __future__ import annotations

import pytest

from aimlab.sag.core.adapters import (
    Capability,
    MissingCapabilityError,
    defaults,
    has_capability,
    registry,
    require_capability,
)
from aimlab.sag.exceptions import ConfigError


# ── registry:默认 provider 与显式选择 ──────────────────────────────
def test_default_providers_are_lightweight_stack() -> None:
    assert isinstance(registry.create_llm(), defaults.OpenAILLMAdapter)
    assert isinstance(registry.create_embedding(), defaults.OpenAIEmbeddingAdapter)
    assert isinstance(registry.create_rerank(), defaults.HTTPRerankAdapter)
    assert isinstance(registry.create_vector_store(), defaults.LanceDBVectorStore)
    rel = registry.create_relational_store()
    assert isinstance(rel, defaults.SqlAlchemyRelationalStore)
    assert rel.provider == "sqlite"  # 默认关系库=sqlite(零基础设施)


def test_relational_provider_selection() -> None:
    for name in ("mysql", "postgres", "sqlite"):
        store = registry.create_relational_store(name)
        assert store.provider == name


def test_unknown_provider_raises_clear_error() -> None:
    with pytest.raises(ConfigError):
        registry.create_vector_store("does-not-exist")
    with pytest.raises(ConfigError):
        registry.create("nope")


def test_construction_has_no_side_effects() -> None:
    # 惰性:构造不应触发任何底层客户端/连接
    emb = registry.create_embedding()
    assert emb._client is None
    llm = registry.create_llm()
    assert llm._client is None


async def test_physical_single_postgres_uses_two_independent_runtimes() -> None:
    """相同目标表示物理单库，不表示复用 engine/连接池。"""
    from aimlab.sag.config import (
        EmbeddingConfig,
        EngineConfig,
        LLMConfig,
        PgVectorConfig,
        PostgresConnectionConfig,
        RelationalConfig,
    )
    from aimlab.sag.core.resources import build_container

    cfg = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(
            provider="postgres", host="pg", user="u", password="p", database="sag"
        ),
        vector=PgVectorConfig(
            connection=PostgresConnectionConfig(host="pg", user="u", password="p", database="sag")
        ),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )

    container = build_container(cfg)
    try:
        assert container.relational.runtime is not container.vector.runtime
        assert container.relational.runtime.database_url == container.vector.runtime.database_url
    finally:
        await container.aclose()


async def test_physical_single_oceanbase_uses_two_independent_runtimes() -> None:
    """OceanBase 单库也只共享物理目标，不共享 engine/连接池。"""
    from aimlab.sag.config import (
        EmbeddingConfig,
        EngineConfig,
        LLMConfig,
        OceanBaseConnectionConfig,
        OceanBaseVectorConfig,
        RelationalConfig,
    )
    from aimlab.sag.core.resources import build_container

    cfg = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(
            provider="oceanbase", host="ob", user="u", password="p", database="sag"
        ),
        vector=OceanBaseVectorConfig(
            connection=OceanBaseConnectionConfig(host="ob", user="u", password="p", database="sag")
        ),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )

    container = build_container(cfg)
    try:
        assert container.relational.runtime is not container.vector.runtime
        assert container.relational.runtime.database_url == container.vector.runtime.database_url
    finally:
        await container.aclose()


@pytest.mark.parametrize("relational_provider", ["mysql", "postgres", "sqlite", "oceanbase"])
@pytest.mark.parametrize(
    ("vector_config", "expected_vector_provider"),
    [
        ("lancedb", "lancedb"),
        ("elasticsearch", "es"),
        ("pgvector", "pgvector"),
        ("oceanbase", "oceanbase"),
    ],
)
def test_all_relational_vector_combinations_construct_without_coupling(
    relational_provider: str,
    vector_config: str,
    expected_vector_provider: str,
) -> None:
    """四种关系库 × 四种向量库均可独立组合，构造阶段不连接网络。"""
    from aimlab.sag.config import (
        ElasticsearchVectorConfig,
        EmbeddingConfig,
        EngineConfig,
        LanceDBVectorConfig,
        LLMConfig,
        OceanBaseConnectionConfig,
        OceanBaseVectorConfig,
        PgVectorConfig,
        PostgresConnectionConfig,
        RelationalConfig,
    )
    from aimlab.sag.core.resources import build_container

    vectors = {
        "lancedb": LanceDBVectorConfig(path="/tmp/sag-combination-lancedb"),
        "elasticsearch": ElasticsearchVectorConfig(hosts=["http://es:9200"]),
        "pgvector": PgVectorConfig(
            connection=PostgresConnectionConfig(
                host="vector-pg", user="u", password="p", database="v"
            )
        ),
        "oceanbase": OceanBaseVectorConfig(
            connection=OceanBaseConnectionConfig(
                host="vector-ob", user="u", password="p", database="v"
            )
        ),
    }
    relational = RelationalConfig(
        provider=relational_provider,
        path="/tmp/sag-combination.db" if relational_provider == "sqlite" else "",
    )
    cfg = EngineConfig(
        storage_mode="normal",
        relational=relational,
        vector=vectors[vector_config],
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )

    container = build_container(cfg)
    assert container.relational.provider == relational_provider
    assert container.vector.provider == expected_vector_provider


async def test_neutral_vector_store_contract_on_lancedb(tmp_path) -> None:
    """Repository-facing contract contains no ES response shape or DSL."""
    from aimlab.sag.config import LanceDBVectorConfig
    from aimlab.sag.core.adapters import Filter, VectorQuery, VectorRecord

    store = defaults.LanceDBVectorStore(
        LanceDBVectorConfig(path=str(tmp_path / "vectors")),
        storage_mode="normal",
        embedding_dimensions=16,
    )
    try:
        result = await store.upsert(
            "entity_vectors",
            [
                VectorRecord(
                    id="e1",
                    payload={
                        "entity_id": "e1",
                        "data_source_id": "s1",
                        "type": "person",
                        "name": "Alice",
                    },
                    vectors={"vector": [1.0] + [0.0] * 15},
                ),
                VectorRecord(
                    id="e2",
                    payload={
                        "entity_id": "e2",
                        "data_source_id": "s2",
                        "type": "person",
                        "name": "Bob",
                    },
                    vectors={"vector": [0.0, 1.0] + [0.0] * 14},
                ),
            ],
        )
        assert result.succeeded_ids == ("e1", "e2")
        assert result.failed_items == ()

        records = await store.get_many("entity_vectors", ["e2", "missing", "e1"])
        assert [record.id for record in records] == ["e2", "e1"]
        assert records[0].payload["name"] == "Bob"

        hits = await store.query(
            "entity_vectors",
            VectorQuery(
                vector=[1.0] + [0.0] * 15,
                filters=Filter.eq("data_source_id", "s1"),
                limit=2,
            ),
        )
        assert [hit.id for hit in hits] == ["e1"]
        assert hits[0].payload["name"] == "Alice"
        assert "_source" not in hits[0].payload

        deleted = await store.delete("entity_vectors", ["e1", "missing"])
        assert deleted.succeeded_ids == ("e1", "missing")
        assert deleted.failed_items == ()
    finally:
        await store.close()


async def test_lancedb_projects_named_vectors_only_when_requested(tmp_path) -> None:
    from aimlab.sag.config import LanceDBVectorConfig
    from aimlab.sag.core.adapters import VectorQuery, VectorRecord

    store = defaults.LanceDBVectorStore(
        LanceDBVectorConfig(path=str(tmp_path / "vectors")), embedding_dimensions=16
    )
    vectors = {
        "heading_vector": [1.0] + [0.0] * 15,
        "content_vector": [0.0, 1.0] + [0.0] * 14,
    }
    payload = {"data_source_id": "s", "source_id": "doc", "heading": "Demo", "content": "turbine"}
    try:
        await store.upsert("source_chunks", [VectorRecord("c", payload, vectors)])
        [record] = await store.get_many("source_chunks", ["c"])
        assert record.vectors == vectors
        for options in (
            {},
            {"distinct_field": "source_id"},
            {"text": "turbine", "text_fields": ("content",)},
            {"vector": vectors["content_vector"], "vector_field": "content_vector"},
        ):
            [plain] = await store.query("source_chunks", VectorQuery(**options))
            [full] = await store.query(
                "source_chunks", VectorQuery(include_vectors=True, **options)
            )
            assert plain.id == full.id == "c"
            assert plain.payload == full.payload == record.payload
            assert plain.vectors == {}
            assert full.vectors == vectors, options
    finally:
        await store.close()


@pytest.mark.parametrize("provider", ["es", "lancedb", "pgvector", "oceanbase"])
async def test_all_vector_providers_expose_the_same_neutral_contract(provider: str) -> None:
    """All provider adapters expose one DTO contract without a public raw escape hatch."""
    from aimlab.sag.core.adapters import Filter, VectorQuery, VectorRecord, VectorStore

    class FakeProviderBackend:
        def __init__(self) -> None:
            self.documents: dict[str, dict] = {}
            self.schema_names: set[str] = set()
            self.last_routing = None
            self.refreshed_indexes: tuple[str, ...] = ()

        async def bulk_index(self, collection, documents, return_details=False, routing=None):
            del collection, return_details
            self.last_routing = routing
            for document in documents:
                self.documents[str(document["id"])] = dict(document)
            return {
                "success_count": len(documents),
                "error_count": 0,
                "errors": [],
            }

        async def get_document(self, collection, record_id):
            del collection
            return self.documents.get(record_id)

        async def search(self, index, query, size, return_full_response=False):
            del index, return_full_response
            wanted = set(query.get("ids", {}).get("values", []))
            hits = [
                {"id": record_id, "source": document, "score": 0.0}
                for record_id, document in self.documents.items()
                if record_id in wanted
            ][:size]
            return {"hits": hits, "total": len(hits)}

        async def vector_search(
            self,
            index,
            field,
            vector,
            size,
            filter_query=None,
            include_vector=False,
        ):
            del index, field, vector, filter_query, include_vector
            return [
                {**document, "_score": 0.9} for document in list(self.documents.values())[:size]
            ]

        async def delete_document(self, collection, record_id, routing=None):
            del collection, routing
            return self.documents.pop(record_id, None) is not None

        async def schema_index_names(self):
            return frozenset(self.schema_names)

        async def schema_table_names(self):
            return frozenset(self.schema_names)

        async def validate_declared_index(self, name, dimensions):
            assert name in self.schema_names and dimensions == 2

        async def validate_declared_table(self, name, dimensions):
            assert name in self.schema_names and dimensions == 2

        async def create_declared_index(self, name, dimensions):
            assert dimensions == 2
            self.schema_names.add(name)

        async def create_declared_table(self, name, dimensions):
            assert dimensions == 2
            self.schema_names.add(name)

        async def refresh_indexes(self, indexes, *, allow_missing=False):
            self.refreshed_indexes = tuple(indexes)

    store = registry.create_vector_store(provider)
    backend = FakeProviderBackend()
    store._client = backend

    assert isinstance(store, VectorStore)
    if provider == "oceanbase":
        assert store.lexical_unavailable_reason == "oceanbase_fts_not_validated"
        assert Capability.LEXICAL_SEARCH not in store.capabilities
    assert not hasattr(store, "raw")
    result = await store.upsert(
        "entity_vectors",
        [
            VectorRecord(
                "e1",
                {"entity_id": "e1", "data_source_id": "s1", "name": "Alice"},
                {"vector": [1.0, 0.0]},
            )
        ],
    )
    assert result.succeeded_ids == ("e1",)
    if provider == "es":
        assert backend.last_routing == "s1"
    assert [record.id for record in await store.get_many("entity_vectors", ["e1"])] == ["e1"]
    hits = await store.query(
        "entity_vectors",
        VectorQuery(vector=[1.0, 0.0], filters=Filter.eq("data_source_id", "s1")),
    )
    assert [(hit.id, hit.score) for hit in hits] == [("e1", 0.9)]
    assert hits[0].vectors == {}

    await store.create_schema_object("entity_vectors", 2)
    assert await store.schema_object_names() == frozenset({"entity_vectors"})
    await store.validate_schema_object("entity_vectors", 2)
    await store.publish(("source_chunks", "event_vectors_wide", "source_chunks"))
    assert backend.refreshed_indexes == (
        ("source_chunks", "event_vectors_wide") if provider == "es" else ()
    )
    assert (await store.delete("entity_vectors", ["e1"])).succeeded_ids == ("e1",)
    missing = await store.delete("entity_vectors", ["e1", "never-written"])
    assert missing.succeeded_ids == ("e1", "never-written")
    assert missing.failed_items == ()


async def test_es_publish_failure_is_retryable_vector_sync_error() -> None:
    from aimlab.sag.exceptions import VectorSyncError

    class FailingRefreshBackend:
        async def refresh_indexes(self, indexes):
            del indexes
            raise TimeoutError("provider did not respond")

    store = defaults.ESVectorStore()
    store._client = FailingRefreshBackend()

    with pytest.raises(VectorSyncError) as captured:
        await store.publish(("source_chunks", "event_vectors_wide"))

    assert captured.value.provider == "es"
    assert captured.value.failed_ids == ("query_visibility",)


@pytest.mark.parametrize("store_cls", [defaults.ESVectorStore, defaults.PgVectorStoreAdapter])
async def test_upsert_rejects_reserved_ids_before_dispatch(store_cls) -> None:
    from aimlab.sag.core.adapters import VectorRecord
    from aimlab.sag.exceptions import InvalidInputError

    store = store_cls()
    for record in (
        VectorRecord("target", {"id": "other"}),
        VectorRecord("target", {"_id": "other"}),
        VectorRecord("target", {}, {"_id": [1.0]}),
        VectorRecord("", {}),
    ):
        with pytest.raises(InvalidInputError):
            await store.upsert("entity_vectors", [VectorRecord("first", {}), record])


async def test_es_bulk_failure_without_item_ids_marks_the_batch_failed() -> None:
    from aimlab.sag.core.adapters import VectorRecord

    class FailingBulkBackend:
        async def bulk_index(self, collection, documents, **kwargs):
            del collection, documents, kwargs
            return {
                "success": False,
                "success_count": 0,
                "error_count": 2,
                "errors": [{"error": "connection reset"}],
            }

    store = defaults.ESVectorStore()
    store._client = FailingBulkBackend()
    result = await store.upsert(
        "entity_vectors",
        [
            VectorRecord("e1", {"data_source_id": "s1"}),
            VectorRecord("e2", {"data_source_id": "s1"}),
        ],
    )

    assert result.succeeded_ids == ()
    assert [item.id for item in result.failed_items] == ["e1", "e2"]
    assert all(item.error == "provider bulk failure" for item in result.failed_items)
    assert all("connection reset" not in item.error for item in result.failed_items)


async def test_entity_exact_name_uses_es_keyword_filter() -> None:
    from aimlab.sag.core.storage.repositories import EntityVectorRepository

    class CapturingSearchBackend:
        query = None

        async def search(self, index, query, size, **kwargs):
            del index, size, kwargs
            self.query = query
            return {"hits": [], "total": 0}

    backend = CapturingSearchBackend()
    store = defaults.ESVectorStore()
    store._client = backend
    repository = EntityVectorRepository(store)

    await repository.search_by_names_exact(["Alice Smith"], ["s1"])

    name_filter = backend.query["bool"]["filter"][0]["bool"]["filter"][0]
    assert name_filter == {
        "bool": {
            "should": [{"term": {"name.keyword": "Alice Smith"}}],
            "minimum_should_match": 1,
        }
    }


async def test_non_es_distinct_query_pages_until_limit_is_unique() -> None:
    from aimlab.sag.core.storage.repositories import EventEntityRepository

    class PagingBackend:
        def __init__(self) -> None:
            self.offsets: list[int] = []
            self.rows = [{"id": f"a-{index}", "event_id": "event-a"} for index in range(120)] + [
                {"id": "b-1", "event_id": "event-b"},
                {"id": "c-1", "event_id": "event-c"},
            ]

        async def search(self, index, query, size, from_=0, return_full_response=False, **kwargs):
            del index, query, return_full_response, kwargs
            self.offsets.append(from_)
            page = self.rows[from_ : from_ + size]
            return {"hits": [{"id": row["id"], "source": row, "score": 0.0} for row in page]}

    backend = PagingBackend()
    store = defaults.LanceDBVectorStore()
    store._client = backend
    repository = EventEntityRepository(store)

    event_ids = await repository.get_event_ids_by_entity_ids(["entity-1"], size=2)

    assert event_ids == ["event-a", "event-b"]
    assert backend.offsets == [0, 100]


async def test_es_distinct_query_uses_backend_collapse() -> None:
    from aimlab.sag.core.storage.repositories import EventEntityRepository

    class CollapsingBackend:
        collapse = None

        async def search(self, index, query, size, collapse=None, **kwargs):
            del index, query, size, kwargs
            self.collapse = collapse
            return {"hits": [], "total": 0}

    backend = CollapsingBackend()
    store = defaults.ESVectorStore()
    store._client = backend
    repository = EventEntityRepository(store)

    await repository.get_event_ids_by_entity_ids(["entity-1"], size=2)

    assert backend.collapse == {"field": "event_id"}


async def test_time_range_search_without_bounds_uses_match_all() -> None:
    from aimlab.sag.core.storage.repositories import EventVectorRepository

    class MatchAllBackend:
        query = None

        async def search(self, index, query, size, **kwargs):
            del index, size, kwargs
            self.query = query
            return {
                "hits": [
                    {
                        "id": "event-1",
                        "source": {"event_id": "event-1"},
                        "score": 0.0,
                    }
                ]
            }

    backend = MatchAllBackend()
    store = defaults.LanceDBVectorStore()
    store._client = backend
    repository = EventVectorRepository(store)

    results = await repository.search_by_time_range()

    assert backend.query == {"match_all": {}}
    assert [result["event_id"] for result in results] == ["event-1"]


async def test_filter_sort_is_delegated_before_backend_limit() -> None:
    from aimlab.sag.core.storage.repositories import SourceChunkRepository

    class SortingBackend:
        sort = None

        async def search(self, index, query, size, sort=None, **kwargs):
            del index, query, size, kwargs
            self.sort = sort
            return {
                "hits": [
                    {
                        "id": "chunk-1",
                        "source": {"chunk_id": "chunk-1", "rank": 1},
                        "score": 1.0,
                    }
                ]
            }

    backend = SortingBackend()
    store = defaults.ESVectorStore()
    store._client = backend

    rows = await SourceChunkRepository(store).get_by_source("source-1")

    assert backend.sort == [{"rank": {"order": "asc", "missing": "_last"}}]
    assert rows[0]["rank"] == 1


def test_vector_query_rejects_post_limit_sorting() -> None:
    from aimlab.sag.core.adapters import VectorQuery
    from aimlab.sag.exceptions import InvalidInputError

    with pytest.raises(InvalidInputError, match="sort"):
        VectorQuery(vector=[1.0, 0.0], sort=(("created_time", "desc"),))


async def test_repository_write_failure_reports_provider_collection_and_ids() -> None:
    from aimlab.sag.core.adapters import BulkResult, FailedItem
    from aimlab.sag.core.storage.repositories import SourceChunkRepository
    from aimlab.sag.exceptions import VectorSyncError

    class FailingStore:
        provider = "fake-vector"
        capabilities = frozenset()

        async def upsert(self, collection, records):
            return BulkResult(
                failed_items=tuple(FailedItem(record.id, "write rejected") for record in records)
            )

    repository = SourceChunkRepository(FailingStore())
    with pytest.raises(VectorSyncError) as raised:
        await repository.index_document("source_chunks", "c1", {"id": "c1"})

    error = raised.value
    assert error.provider == "fake-vector"
    assert error.collection == "source_chunks"
    assert error.failed_ids == ("c1",)
    assert "provider item failure" in str(error)
    assert "write rejected" not in str(error)


async def test_vector_batch_retries_only_failed_ids() -> None:
    from aimlab.sag.core.adapters import BulkResult, FailedItem
    from aimlab.sag.utils.batch import VectorBulkUpsertProcessor

    class Store:
        provider = "fake-vector"

    class Repository:
        vector_store = Store()

        def __init__(self) -> None:
            self.retried: list[str] = []

        async def upsert_documents(self, collection, documents):
            del collection, documents
            return BulkResult(
                succeeded_ids=("ok",),
                failed_items=(FailedItem("retry", "temporary"),),
            )

        async def index_document(self, collection, doc_id, document):
            del collection, document
            self.retried.append(doc_id)
            return doc_id

    repository = Repository()
    result = await VectorBulkUpsertProcessor(batch_size=10).process(
        [{"id": "ok"}, {"id": "retry"}], repository, "records"
    )

    assert repository.retried == ["retry"]
    assert result["indexed"] == 2
    assert result["failed"] == 0


async def test_lite_event_saver_persists_128_dimension_event_entity_vector() -> None:
    from types import SimpleNamespace

    from aimlab.sag.core.adapters import BulkResult
    from aimlab.sag.core.storage.repositories import EventEntityRepository
    from aimlab.sag.modules.extract.saver import EventSaver

    class Store:
        provider = "fake-vector"

        def __init__(self) -> None:
            self.records = []

        async def upsert(self, collection, records):
            assert collection == "event_entity_vectors"
            self.records.extend(records)
            return BulkResult(succeeded_ids=tuple(record.id for record in records))

    class Embedding:
        async def batch_generate(self, texts):
            assert texts == ["Acme 的创始人"]
            return [[float(index) for index in range(256)]]

    store = Store()
    repository = EventEntityRepository(store, storage_mode="lite")
    saver = EventSaver(
        session_factory=object(),
        repositories=SimpleNamespace(event_entities=repository),
        embedding=Embedding(),
    )
    association = SimpleNamespace(
        id="assoc-1",
        event_id="event-1",
        entity_id="entity-1",
        description="Acme 的创始人",
        created_time=None,
    )
    event = SimpleNamespace(
        id="event-1",
        generation_id="generation-1",
        event_associations=[association],
        source_type="ARTICLE",
        source_id="article-1",
        article_id="article-1",
        conversation_id=None,
        parent_id=None,
        level=0,
        start_time=None,
        end_time=None,
    )
    config = SimpleNamespace(
        data_source_id="source-1",
        generation_id="generation-1",
        embedding_batch_size=10,
        vector_batch_size=50,
        embedding_concurrency=1,
        vector_write_concurrency=1,
    )

    result = await saver._sync_event_entities([event], config)

    assert result["indexed"] == 1
    assert store.records[0].vectors["vector"] == [float(index) for index in range(128)]


async def test_lite_event_saver_matches_saas_embedding_policy() -> None:
    """lite 写 entity 元数据和 event content vector，不请求 entity/title embedding。"""
    from datetime import datetime
    from types import SimpleNamespace

    from aimlab.sag.core.adapters import BulkResult
    from aimlab.sag.core.storage.repositories import (
        EntityVectorRepository,
        EventVectorRepository,
    )
    from aimlab.sag.modules.extract.config import ExtractionWritePlan
    from aimlab.sag.modules.extract.saver import EventSaver

    class Store:
        provider = "fake-vector"

        def __init__(self) -> None:
            self.records = []

        async def upsert(self, collection, records):
            self.records.extend((collection, record) for record in records)
            return BulkResult(succeeded_ids=tuple(record.id for record in records))

    class Embedding:
        def __init__(self) -> None:
            self.calls = []

        async def batch_generate(self, texts):
            self.calls.append(list(texts))
            return [[float(index) for index in range(256)] for _ in texts]

    store = Store()
    embedding = Embedding()
    entity_repo = EntityVectorRepository(store, storage_mode="lite")
    event_repo = EventVectorRepository(store)
    saver = EventSaver(
        session_factory=object(),
        repositories=SimpleNamespace(entities=entity_repo, events=event_repo),
        embedding=embedding,
    )
    saver._entity_repo_or_none = entity_repo
    saver._event_repo_or_none = event_repo
    config = SimpleNamespace(
        write_plan=ExtractionWritePlan.from_storage_mode("lite"),
        embedding_batch_size=10,
        vector_batch_size=50,
        embedding_max_length=500,
        embedding_concurrency=1,
        vector_write_concurrency=1,
    )
    entity = SimpleNamespace(
        id="entity-1",
        data_source_id="source-1",
        type="organization",
        name="Acme",
        normalized_name=None,
        description="AI company",
        created_time=datetime(2026, 1, 1),
    )
    await saver._batch_sync_entities([entity], config)
    assert embedding.calls == []
    entity_record = store.records[0][1]
    assert entity_record.vectors == {}
    assert entity_record.payload["normalized_name"] == "Acme"

    event = SimpleNamespace(
        id="event-1",
        generation_id="generation-1",
        data_source_id="source-1",
        source_type="ARTICLE",
        source_id="article-1",
        article_id="article-1",
        conversation_id=None,
        chunk_id="chunk-1",
        parent_id=None,
        level=0,
        type="NEWS",
        priority="MEDIUM",
        status="COMPLETED",
        rank=0,
        category="funding",
        title="Acme raised funding",
        summary="Acme raised a round",
        content="The round was led by Pebblebed.",
        keywords=["Acme", "funding"],
        references=["section-1"],
        extra_data={"tags": ["company"]},
        start_time=None,
        end_time=None,
        created_time=datetime(2026, 1, 1),
        event_associations=[],
    )
    await saver._batch_sync_events([event], config)
    assert embedding.calls == [["Acme raised funding\n\nThe round was led by Pebblebed."]]
    event_record = store.records[1][1]
    assert "title_vector" not in event_record.vectors
    assert event_record.payload["title_vector"] is None
    assert len(event_record.vectors["content_vector"]) == 256
    assert event_record.payload["reference"] == {"ids": ["section-1"]}
    assert event_record.payload["keywords"] == {"extracted": ["Acme", "funding"]}


async def test_relation_failure_prevents_vector_sync(monkeypatch) -> None:
    from types import SimpleNamespace

    from aimlab.sag.modules.extract.saver import EventSaver

    saver = EventSaver(
        session_factory=object(),
        repositories=object(),
        embedding=object(),
    )
    vector_calls = 0

    async def fail_relation(events, config):
        del events, config
        raise RuntimeError("relation commit failed")

    async def sync_vector(events, config):
        nonlocal vector_calls
        del events, config
        vector_calls += 1

    async def no_old_state(events, config):
        del events, config
        return {}, []

    monkeypatch.setattr(saver, "_save_to_database", fail_relation)
    monkeypatch.setattr(saver, "_sync_to_vector_store", sync_vector)
    monkeypatch.setattr(
        saver,
        "_active_event_state_for_sources",
        no_old_state,
    )

    config = SimpleNamespace(
        storage_mode="normal",
        generation_id=None,
        source_type="ARTICLE",
        source_id="source",
        write_plan=SimpleNamespace(
            write_event_vectors=False,
            write_event_title_vectors=False,
            write_entity_index=False,
            write_entity_vectors=False,
            write_event_entity_vectors=False,
        ),
    )
    with pytest.raises(RuntimeError, match="relation commit failed"):
        await saver.commit([SimpleNamespace(id="event-1")], config)
    assert vector_calls == 0


async def test_vector_failure_compensates_relation_and_vector_changes(monkeypatch) -> None:
    from types import SimpleNamespace

    from aimlab.sag.exceptions import VectorSyncError
    from aimlab.sag.modules.extract.saver import EventSaver, RelationCommitResult

    saver = EventSaver(
        session_factory=object(),
        repositories=SimpleNamespace(
            events=SimpleNamespace(
                INDEX_NAME="event_vectors_wide",
                vector_store=SimpleNamespace(provider="fake-vector"),
            )
        ),
        embedding=object(),
    )
    relation_committed = False
    relation_rolled_back = False
    vectors_rolled_back = False
    persisted = [SimpleNamespace(id="event-1", generation_id=None)]

    async def save_relation(events, config):
        nonlocal relation_committed
        del events, config
        relation_committed = True
        return RelationCommitResult(event_ids=["event-1"], created_entity_ids=[])

    async def load_relation(event_ids):
        assert event_ids == ["event-1"]
        return persisted

    async def no_old_state(events, config):
        del events, config
        return {}, []

    async def fail_vector(events, config):
        del events, config
        raise VectorSyncError(
            provider="fake-vector",
            collection="event_vectors_wide",
            failed_ids=["event-1"],
        )

    async def capture_vectors(groups):
        assert [repo.INDEX_NAME for repo, _ in groups] == ["event_vectors_wide"]
        return [[]]

    async def restore_vectors(groups, snapshots):
        nonlocal vectors_rolled_back
        del groups, snapshots
        vectors_rolled_back = True
        return []

    async def restore_relations(event_ids, old_statuses):
        nonlocal relation_rolled_back
        assert event_ids == ["event-1"]
        assert old_statuses == {}
        relation_rolled_back = True
        return []

    monkeypatch.setattr(saver, "_save_to_database", save_relation)
    monkeypatch.setattr(
        saver,
        "_active_event_state_for_sources",
        no_old_state,
    )
    monkeypatch.setattr(saver, "_load_events_with_relations", load_relation)
    monkeypatch.setattr(saver, "_sync_to_vector_store", fail_vector)
    monkeypatch.setattr(
        "aimlab.sag.modules.extract.saver.capture_vector_snapshots", capture_vectors
    )
    monkeypatch.setattr(
        "aimlab.sag.modules.extract.saver.restore_vector_snapshots", restore_vectors
    )
    monkeypatch.setattr(saver, "_restore_event_relations", restore_relations)

    config = SimpleNamespace(
        storage_mode="normal",
        generation_id=None,
        source_type="ARTICLE",
        source_id="source",
        write_plan=SimpleNamespace(
            write_event_vectors=True,
            write_event_title_vectors=True,
            write_entity_index=False,
            write_entity_vectors=False,
            write_event_entity_vectors=False,
        ),
    )
    with pytest.raises(VectorSyncError, match="关系与向量变更已全部回滚"):
        await saver.commit(persisted, config)
    assert relation_committed is True
    assert relation_rolled_back is True
    assert vectors_rolled_back is True


# ── registry:注入自定义/测试适配器 ────────────────────────────────
def test_register_custom_adapter() -> None:
    class FakeEmbedding:
        provider = "fake"

        async def generate(self, text: str) -> list[float]:
            return [0.0]

        async def batch_generate(self, texts: list[str]) -> list[list[float]]:
            return [[0.0] for _ in texts]

    registry.register("embedding", "fake", FakeEmbedding)
    try:
        inst = registry.create_embedding("fake")
        assert isinstance(inst, FakeEmbedding)
        assert "fake" in registry.available_providers("embedding")
    finally:
        registry._PROVIDERS["embedding"].pop("fake", None)


# ── 能力模型 ──────────────────────────────────────────────────────
def test_es_capabilities_include_lexical() -> None:
    caps = registry.capabilities("vector", "es")
    assert Capability.VECTOR_KNN in caps
    assert Capability.FILTERED_KNN in caps
    assert Capability.LEXICAL_SEARCH in caps  # ES 原生 BM25


def test_pgvector_capabilities_exclude_lexical() -> None:
    """pgvector 的全文检索是 ILIKE 降级,非真 BM25,不得声明 LEXICAL_SEARCH。"""
    caps = registry.capabilities("vector", "pgvector")
    assert Capability.VECTOR_KNN in caps
    assert Capability.FILTERED_KNN in caps
    assert Capability.LEXICAL_SEARCH not in caps


def test_require_capability_passes_and_fails() -> None:
    es = registry.create_vector_store("es")
    require_capability(es, Capability.LEXICAL_SEARCH)  # 不抛

    class NoLexical:
        provider = "numpy_blob"
        capabilities = frozenset({Capability.VECTOR_KNN})

    store = NoLexical()
    assert not has_capability(store, Capability.LEXICAL_SEARCH)
    with pytest.raises(MissingCapabilityError):
        require_capability(store, Capability.LEXICAL_SEARCH, context="rrf")


async def test_engine_production_search_requires_lexical_capability(monkeypatch) -> None:
    """生产 Profile 在不支持 BM25 的向量后端上必须显式报错,而非静默降级。"""
    from aimlab.sag import DataEngine, EngineConfig
    from aimlab.sag._pipeline_adapters import BuiltinSearchAdapter
    from aimlab.sag.config import EmbeddingConfig, LLMConfig, RelationalConfig
    from aimlab.sag.core.resources import ResourceContainer
    from aimlab.sag.core.storage.repositories.search_scope import ActiveGenerationScope
    from aimlab.sag.engine import _derive_search_capabilities
    from aimlab.sag.modules.search.catalog import builtin_executor_specs
    from aimlab.sag.modules.search.orchestrator import SearchOrchestrator
    from aimlab.sag.modules.search.registry import (
        SearchExecutorRegistry,
        SearchProfileRegistry,
    )
    from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope, SearchStageError

    class NoLexicalStore:
        provider = "no-lexical"
        capabilities = frozenset({Capability.VECTOR_KNN, Capability.FILTERED_KNN})

    cfg = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(provider="mysql", user="u", password="p", database="d"),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    engine = DataEngine(cfg)
    # 伪造已启动状态:能力校验发生在任何 DB/网络访问之前
    engine._started = True
    engine._resources = ResourceContainer(
        llm=object(),
        embedding=object(),
        rerank=object(),
        vector=NoLexicalStore(),
        relational=object(),
    )

    async def active_scope(
        data_source_ids: tuple[str, ...],
        source_ids: tuple[str, ...] = (),
    ) -> ActiveGenerationScope:
        del source_ids
        return ActiveGenerationScope(data_source_ids=data_source_ids)

    monkeypatch.setattr(engine, "_resolve_active_generations", active_scope)

    profiles = SearchProfileRegistry.with_builtins()
    executors = SearchExecutorRegistry(
        builtin_executor_specs(
            session_factory=object(),
            repositories=object(),
            embedding=object(),
            llm=object(),
            rerank=object(),
            prompts=object(),
        )
    )
    engine._search_adapter = BuiltinSearchAdapter(
        orchestrator=SearchOrchestrator(
            profiles=profiles,
            executors=executors,
            available_capabilities=_derive_search_capabilities(cfg, engine._resources),
        )
    )
    with pytest.raises(SearchStageError) as exc_info:
        await engine.search(
            SearchRequest(
                query="q",
                scope=SearchScope(data_source_ids=("ds",)),
                options=SearchOptions(strategy="pruned_expand_rff"),
            )
        )
    assert exc_info.value.code.startswith("missing_search_capability:")


async def test_default_and_limited_reuse_identities_use_effective_client_configuration(monkeypatch):
    import json

    from aimlab.sag.config import EmbeddingConfig, RuntimeLimits
    from aimlab.sag.core.adapters.limited import LimitedEmbeddingAdapter, LimitedLLMAdapter
    from aimlab.sag.runtime import RuntimeGovernor

    monkeypatch.setenv("OPENAI_BASE_URL", "https://actual.internal/v1")
    llm = defaults.OpenAILLMAdapter(model_config={"model": "model", "api_key": "secret"})
    same = defaults.OpenAILLMAdapter(
        model_config={"model": "model", "api_key": "other", "timeout": 8, "max_retries": 0}
    )
    changed = defaults.OpenAILLMAdapter(
        model_config={"model": "model", "api_key": "other", "temperature": 0.2}
    )
    embedding = defaults.OpenAIEmbeddingAdapter(
        config=EmbeddingConfig(model="embedding", api_key="secret")
    )
    governor = RuntimeGovernor(RuntimeLimits())
    try:
        identity = LimitedLLMAdapter(llm, governor).reuse_identity()
        assert identity is not None
        assert identity.provider == "openai"
        assert identity.endpoint == "https://actual.internal/v1/"
        assert identity == same.reuse_identity()
        assert identity != changed.reuse_identity()
        assert "secret" not in repr(identity)
        assert json.loads(identity.output_options_json)["max_tokens"] == 30000
        prepared = LimitedEmbeddingAdapter(embedding, governor).prepare_input("text")
        assert prepared is not None
        assert prepared.model_identity.endpoint == "https://actual.internal/v1/"
        owned_client = embedding._client
        assert await embedding._get() is owned_client
        assert LimitedLLMAdapter(object(), governor).reuse_identity() is None
        assert LimitedEmbeddingAdapter(object(), governor).prepare_input("text") is None
    finally:
        for adapter in (llm, same, changed, embedding):
            await adapter.close()
    assert owned_client.client.is_closed


async def test_llm_identity_changes_with_structured_formatter_and_effective_provider():
    from aimlab.sag.core.ai.factory import create_llm_client

    schema = await create_llm_client(
        model_config={"model": "model", "api_key": "k", "structured_output_mode": "json_schema"}
    )
    prompt = await create_llm_client(
        model_config={"model": "model", "api_key": "k", "structured_output_mode": "prompt_only"}
    )
    routed = await create_llm_client(
        model_config={
            "model": "model",
            "api_key": "k",
            "base_url": "https://proxy.internal/v1",
            "provider": "litellm",
        }
    )
    try:
        assert schema.reuse_identity() != prompt.reuse_identity()
        assert schema.reuse_identity().provider == "openai"
        assert routed.reuse_identity().provider == "litellm"
        assert routed.reuse_identity().model == "openai/model"
    finally:
        for client in (schema, prompt, routed):
            await client.close()


@pytest.mark.parametrize(
    "dimensions, first, second",
    [
        (16, {"heading_vector": None}, {"content_vector": [1.0] * 4}),
        (None, {"heading_vector": [1.0] * 2}, {"content_vector": [1.0] * 4}),
        (None, {}, {"heading_vector": [1.0] * 2, "content_vector": [1.0] * 4}),
        (None, {}, {"content_vector": []}),
    ],
)
async def test_sql_rejects_invalid_batch_before_creating_columns(dimensions, first, second):
    from aimlab.sag.core.storage.oceanbase_store import OceanBaseVectorStore
    from aimlab.sag.core.storage.pgvector_store import PgVectorStore
    from aimlab.sag.exceptions import InvalidInputError

    for backend in (PgVectorStore, OceanBaseVectorStore):
        # A missing runtime would raise ConfigError if validation reached any SQL.
        store = backend(embedding_dimensions=dimensions)
        with pytest.raises(InvalidInputError, match=r"source_chunks\.content_vector"):
            await store.bulk_index("source_chunks", [{"id": "a", **first}, {"id": "b", **second}])


@pytest.mark.parametrize("split_width", [None, 2])
async def test_oceanbase_upsert_distinguishes_missing_and_null_vectors(monkeypatch, split_width):
    import json
    from unittest.mock import AsyncMock, MagicMock

    from aimlab.sag.core.storage.oceanbase_store import OceanBaseVectorStore

    runtime = MagicMock()
    write = AsyncMock()
    runtime.engine.return_value.begin.return_value.__aenter__.return_value.execute = write
    raw = OceanBaseVectorStore(runtime=runtime)
    monkeypatch.setattr(raw, "_ensure_table", AsyncMock())
    monkeypatch.setattr(raw, "_split_width", AsyncMock(return_value=split_width))
    base = {"content_vector": [1.0, 0.0], "references": list(range(2**53, 2**53 + 10))}
    await raw.index_document("source_chunks", base, "chunk")
    await raw.index_document("source_chunks", {**base, "heading_vector": None}, "chunk")
    omitted, cleared = write.await_args_list
    assert "heading_vector" not in str(omitted.args[0])
    sql, params = cleared.args
    assert "heading_vector" in str(sql).split("ON DUPLICATE KEY UPDATE")[1]
    assert params["heading_vector"] is None
    assert params["content_vector"] == omitted.args[1]["content_vector"]
    assert json.loads(params["references"]) == base["references"]


async def test_pgvector_adapter_explicitly_reads_and_decodes_named_vectors(monkeypatch):
    from types import SimpleNamespace

    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    from aimlab.sag.core.adapters import VectorQuery
    from aimlab.sag.core.storage.pgvector_store import PgVectorStore

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    raw = PgVectorStore(runtime=SimpleNamespace(engine=lambda: engine))

    async def table_exists(table):
        return table == "source_chunks"

    async def columns(table, include_vector):
        assert table == "source_chunks"
        return (
            ["id", "heading", "heading_vector", "content_vector"]
            if include_vector
            else ["id", "heading"]
        )

    monkeypatch.setattr(raw, "_table_exists", table_exists)
    monkeypatch.setattr(raw, "_scalar_columns", columns)
    adapter = defaults.PgVectorStoreAdapter()
    adapter._client = raw
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "CREATE TABLE source_chunks (id TEXT PRIMARY KEY, heading TEXT, heading_vector TEXT, content_vector TEXT)"
                )
            )
            await conn.execute(
                text(
                    "INSERT INTO source_chunks VALUES (:id, :heading, :heading_vector, :content_vector)"
                ),
                {
                    "id": "c1",
                    "heading": "title",
                    "heading_vector": "[0.25,0.75]",
                    "content_vector": "[0.5,0.5]",
                },
            )
        records = await adapter.get_many("source_chunks", ["missing", "c1"])
        assert [record.id for record in records] == ["c1"]
        assert records[0].vectors == {"heading_vector": [0.25, 0.75], "content_vector": [0.5, 0.5]}
        assert records[0].payload == {"heading": "title"}
        assert await raw.get_document("source_chunks", "c1") == {"id": "c1", "heading": "title"}
        for distinct in (None, "heading"):
            query = VectorQuery(include_vectors=True, distinct_field=distinct)
            [hit] = await adapter.query("source_chunks", query)
            assert hit.vectors == records[0].vectors and hit.payload == records[0].payload
        [plain] = await adapter.query("source_chunks", VectorQuery())
        assert plain.vectors == {} and plain.payload == {"heading": "title"}
        assert await raw.count_documents("source_chunks", {"term": {"id": "missing"}}) == 0
    finally:
        await engine.dispose()


async def test_replaced_structured_formatter_disables_unknown_model_reuse(monkeypatch):
    from aimlab.sag.core.ai import structured
    from aimlab.sag.core.ai.factory import create_llm_client

    class CustomFormatter(structured.JsonSchemaFormatter):
        def build(self, response_schema):
            return {"custom_output": response_schema}

    monkeypatch.setitem(structured._FORMATTERS, "json_schema", CustomFormatter)
    client = await create_llm_client(model_config={"model": "model", "api_key": "k"})
    try:
        assert client.reuse_identity() is None
    finally:
        await client.close()
