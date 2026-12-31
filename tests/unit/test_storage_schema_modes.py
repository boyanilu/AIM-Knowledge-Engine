"""normal/lite 关系 schema 识别、拒错连和不修改旧表验收。"""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest
from sqlalchemy import text
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.schema import CreateTable

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig, RelationalConfig
from aimlab.sag.exceptions import (
    StorageInitializationRequiredError,
    StorageModeMismatchError,
    StorageModeUndeterminedError,
    StorageSchemaMismatchError,
)


def _config(mode: str, data_dir, db_path, *, dimensions: int | None = None) -> EngineConfig:
    return EngineConfig(
        storage_mode=mode,  # type: ignore[arg-type]
        data_dir=str(data_dir),
        relational=RelationalConfig(provider="sqlite", path=str(db_path)),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e", schema_dimensions=dimensions),
    )


def _tables(db_path) -> set[str]:
    with sqlite3.connect(db_path) as connection:
        return {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }


def test_relation_manifests_use_separate_metadata_with_same_business_tables() -> None:
    from aimlab.sag.db.base import Base
    from aimlab.sag.db.schema import mode_metadata

    normal = mode_metadata("normal")
    lite = mode_metadata("lite")
    assert normal is not lite and normal is not Base.metadata and lite is not Base.metadata
    assert "event_entity_embedding" not in normal.tables
    assert "event_entity_embedding" not in lite.tables
    assert set(normal.tables) == set(lite.tables)
    assert "sag_schema_meta" in normal.tables


@pytest.mark.parametrize("mode", ("normal", "lite"))
@pytest.mark.parametrize("dialect", ("postgresql", "dm"))
def test_ddl_metadata_uses_schema_unique_index_names(mode: str, dialect: str) -> None:
    from aimlab.sag.db.schema import _ddl_metadata, mode_metadata

    contract_metadata = mode_metadata(mode)  # type: ignore[arg-type]
    ddl_metadata = _ddl_metadata(mode, dialect)  # type: ignore[arg-type]

    assert ddl_metadata is not contract_metadata
    relation_names = set(ddl_metadata.tables)
    index_names: list[str] = []
    for table in ddl_metadata.sorted_tables:
        if dialect == "dm":
            keys = [(tuple(idx.columns.keys()), idx.unique) for idx in table.indexes]
            assert len(keys) == len(set(keys))
        for index in table.indexes:
            assert index.name is not None
            assert index.name not in relation_names
            relation_names.add(index.name)
            index_names.append(index.name)

    assert len(index_names) == len(set(index_names))
    assert (
        sum(
            index.name == "idx_data_source_id"
            for table in contract_metadata.sorted_tables
            for index in table.indexes
        )
        == 4
    )


def test_mysql_ddl_metadata_preserves_contract_index_names() -> None:
    from aimlab.sag.db.schema import _ddl_metadata, mode_metadata

    contract_metadata = mode_metadata("normal")

    assert _ddl_metadata("normal", "mysql") is contract_metadata


def test_mysql_tinyint_one_matches_boolean_contract() -> None:
    from sqlalchemy import Boolean
    from sqlalchemy.dialects.mysql import TINYINT

    from aimlab.sag.db.schema import _type_signature

    assert _type_signature(TINYINT(display_width=1)) == _type_signature(Boolean())
    assert _type_signature(TINYINT(display_width=2)) != _type_signature(Boolean())


def test_boolean_server_defaults_compile_for_postgresql() -> None:
    from aimlab.sag.db.models import (
        ChatConversation,
        SAGDataSourceManifest,
        SAGSourceManifest,
    )

    dialect = postgresql.dialect()
    data_source_ddl = str(CreateTable(SAGDataSourceManifest.__table__).compile(dialect=dialect))
    source_ddl = str(CreateTable(SAGSourceManifest.__table__).compile(dialect=dialect))
    conversation_ddl = str(CreateTable(ChatConversation.__table__).compile(dialect=dialect))

    assert "active BOOLEAN DEFAULT true NOT NULL" in data_source_ddl
    assert "cleanup_required BOOLEAN DEFAULT false NOT NULL" in source_ddl
    assert "is_main BOOLEAN DEFAULT false NOT NULL" in conversation_ddl


@pytest.mark.parametrize("mode", ("normal", "lite"))
async def test_sqlite_creates_common_manifest_and_mode_marker(tmp_path, mode: str) -> None:
    db_path = tmp_path / f"{mode}.db"
    async with DataEngine(_config(mode, tmp_path, db_path), health_check=False):
        pass

    names = _tables(db_path)
    assert "event_entity_embedding" not in names
    assert "sag_schema_meta" in names
    assert {"data_source", "chat_conversation", "chat_message"} <= names
    assert "chat_participant" not in names
    with sqlite3.connect(db_path) as connection:
        assert connection.execute(
            "SELECT storage_mode FROM sag_schema_meta WHERE id = 1"
        ).fetchone() == (mode,)


@pytest.mark.parametrize(("created", "opened"), (("normal", "lite"), ("lite", "normal")))
async def test_wrong_mode_is_rejected_before_ddl(tmp_path, created: str, opened: str) -> None:
    db_path = tmp_path / "shared.db"
    async with DataEngine(_config(created, tmp_path, db_path), health_check=False):
        pass
    before = _tables(db_path)

    with pytest.raises(StorageModeMismatchError):
        await DataEngine(_config(opened, tmp_path, db_path), health_check=False).start()

    assert _tables(db_path) == before


async def test_sqlite_wal_waits_for_schema_validation(tmp_path) -> None:
    db_path = tmp_path / "shared.db"
    await DataEngine(_config("normal", tmp_path, db_path)).init_schema()
    config = _config("lite", tmp_path, db_path)
    assert config.relational is not None
    config.relational.sqlite_wal = True
    with pytest.raises(StorageModeMismatchError):
        await DataEngine(config).init_schema()
    with closing(sqlite3.connect(db_path)) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("delete",)

    config.storage_mode = "normal"
    async with DataEngine(config) as engine:
        pool = engine.resources.relational.engine()
        async with pool.connect() as first, pool.connect() as second:
            for conn in (first, second):
                assert await conn.scalar(text("PRAGMA journal_mode")) == "wal"
                assert await conn.scalar(text("SELECT count(*) FROM sag_schema_meta")) == 1


@pytest.mark.parametrize(("created", "opened"), (("normal", "lite"), ("lite", "normal")))
async def test_default_local_path_is_reused_and_wrong_mode_is_detected(
    tmp_path, created: str, opened: str
) -> None:
    """storage_mode 不改写 data_dir；切模式必须打开旧库并拒绝错连。"""
    data_dir = tmp_path / "existing-store"

    def implicit_config(mode: str) -> EngineConfig:
        return EngineConfig(
            storage_mode=mode,  # type: ignore[arg-type]
            data_dir=str(data_dir),
            llm=LLMConfig(api_key="k", model="m"),
            embedding=EmbeddingConfig(model="e"),
        )

    first = implicit_config(created)
    assert first.relational is not None
    assert first.relational.path == str(data_dir / "sag.db")
    async with DataEngine(first, health_check=False):
        pass

    before = _tables(data_dir / "sag.db")
    second = implicit_config(opened)
    assert second.relational is not None
    assert second.relational.path == first.relational.path
    with pytest.raises(StorageModeMismatchError):
        await DataEngine(second, health_check=False).start()

    assert _tables(data_dir / "sag.db") == before


async def test_existing_table_missing_column_fails_during_start(tmp_path) -> None:
    db_path = tmp_path / "broken.db"
    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE data_source (id CHAR(36) PRIMARY KEY)")

    engine = DataEngine(_config("normal", tmp_path, db_path), health_check=False)
    with pytest.raises(StorageSchemaMismatchError, match="data_source"):
        await engine.start()
    assert engine._started is False
    assert _tables(db_path) == {"data_source"}


async def test_sqlite_recreates_only_a_fully_missing_table(tmp_path) -> None:
    db_path = tmp_path / "normal.db"
    config = _config("normal", tmp_path, db_path)
    async with DataEngine(config, health_check=False):
        pass

    with sqlite3.connect(db_path) as connection:
        connection.execute("DROP TABLE kb_document")
        before_rows = connection.execute("SELECT count(*) FROM entity_type").fetchone()[0]

    async with DataEngine(config, health_check=False) as engine:
        async with engine._session_factory() as session:
            after_rows = (await session.execute(text("SELECT count(*) FROM entity_type"))).scalar()

    assert "kb_document" in _tables(db_path)
    assert after_rows == before_rows


async def test_existing_table_missing_required_index_fails_without_repair(tmp_path) -> None:
    db_path = tmp_path / "missing-index.db"
    config = _config("normal", tmp_path, db_path)
    async with DataEngine(config, health_check=False):
        pass
    with sqlite3.connect(db_path) as connection:
        connection.execute("DROP INDEX idx_created")

    with pytest.raises(StorageSchemaMismatchError, match="source_chunk"):
        await DataEngine(config, health_check=False).start()

    with sqlite3.connect(db_path) as connection:
        indexes = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='index'")
        }
    assert "idx_created" not in indexes


async def test_unrelated_host_table_does_not_affect_mode_detection(tmp_path) -> None:
    db_path = tmp_path / "host-table.db"
    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE host_task (id INTEGER PRIMARY KEY, payload TEXT)")
        connection.execute("INSERT INTO host_task(payload) VALUES ('keep')")

    async with DataEngine(_config("normal", tmp_path, db_path), health_check=False):
        pass

    with sqlite3.connect(db_path) as connection:
        assert connection.execute("SELECT payload FROM host_task").fetchone() == ("keep",)


async def test_missing_lite_mode_marker_cannot_be_inferred_from_shared_vectors(
    tmp_path,
) -> None:
    """四个向量对象在两种模式中相同，缺 marker 时必须拒绝猜测。"""
    db_path = tmp_path / "lite.db"
    config = _config("lite", tmp_path, db_path, dimensions=16)
    async with DataEngine(config, health_check=False):
        pass
    with sqlite3.connect(db_path) as connection:
        connection.execute("DROP TABLE sag_schema_meta")

    with pytest.raises(StorageModeUndeterminedError):
        await DataEngine(config, health_check=False).start()
    assert "sag_schema_meta" not in _tables(db_path)


async def test_existing_mode_marker_without_singleton_row_is_rejected(tmp_path) -> None:
    db_path = tmp_path / "lite-without-marker-row.db"
    config = _config("lite", tmp_path, db_path, dimensions=16)
    async with DataEngine(config, health_check=False):
        pass
    with sqlite3.connect(db_path) as connection:
        connection.execute("DELETE FROM sag_schema_meta WHERE id = 1")

    with pytest.raises(StorageSchemaMismatchError, match="storage_mode 标记"):
        await DataEngine(config, health_check=False).start()


async def test_unmanaged_table_is_ignored_and_preserved(tmp_path) -> None:
    db_path = tmp_path / "unmanaged-lite.db"
    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE host_audit_log (id INTEGER PRIMARY KEY)")

    async with DataEngine(
        _config("lite", tmp_path, db_path),
        health_check=False,
    ):
        pass

    names = _tables(db_path)
    assert "host_audit_log" in names
    assert "sag_schema_meta" in names
    with sqlite3.connect(db_path) as connection:
        assert connection.execute(
            "SELECT storage_mode FROM sag_schema_meta WHERE id = 1"
        ).fetchone() == ("lite",)


async def test_unmanaged_table_with_valid_marker_is_ignored(tmp_path) -> None:
    """非 SAG 表不覆盖合法 marker，也不被 SAG 修改或删除。"""
    db_path = tmp_path / "normal-with-unmanaged.db"
    config = _config("normal", tmp_path, db_path)
    async with DataEngine(config, health_check=False):
        pass

    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE host_audit_log (id INTEGER PRIMARY KEY)")

    async with DataEngine(config, health_check=False):
        pass

    assert "host_audit_log" in _tables(db_path)


async def test_server_start_contract_reports_missing_without_ddl(tmp_path) -> None:
    from aimlab.sag.db.schema import prepare_relation_schema

    db_path = tmp_path / "server-simulation.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    try:
        with pytest.raises(StorageInitializationRequiredError) as caught:
            await prepare_relation_schema(
                engine,
                provider="mysql",
                storage_mode="normal",
                explicit_init=False,
            )
        assert "data_source" in caught.value.missing_objects
        assert _tables(db_path) == set()
    finally:
        await engine.dispose()


@pytest.mark.parametrize(
    ("mode", "expected"),
    (
        (
            "normal",
            {
                "entity_vectors",
                "event_vectors_wide",
                "event_entity_vectors",
                "source_chunks",
            },
        ),
        (
            "lite",
            {
                "entity_vectors",
                "event_vectors_wide",
                "event_entity_vectors",
                "source_chunks",
            },
        ),
    ),
)
async def test_lancedb_creates_only_selected_manifest_when_dimensions_known(
    tmp_path, mode: str, expected: set[str]
) -> None:
    from aimlab.sag.core.storage.lancedb_store import LanceDBStore

    config = _config(mode, tmp_path, tmp_path / f"{mode}.db", dimensions=16)
    async with DataEngine(config, health_check=False):
        pass
    store = LanceDBStore(str(tmp_path / "lancedb"))
    assert await store.schema_table_names() == expected
    if mode == "lite":
        await store.validate_declared_table("event_entity_vectors", 128)
    await store.close()


async def test_invalid_lancedb_schema_fails_before_relation_ddl(tmp_path) -> None:
    import lancedb
    import pyarrow as pa

    vector_dir = tmp_path / "lancedb"
    db = await lancedb.connect_async(str(vector_dir))
    await db.create_table(
        "entity_vectors",
        schema=pa.schema(
            [
                pa.field("id", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), 16)),
                pa.field("name", pa.string()),
            ]
        ),
    )
    relation_path = tmp_path / "must-not-exist.db"
    engine = DataEngine(
        _config("normal", tmp_path, relation_path, dimensions=16), health_check=False
    )

    with pytest.raises(StorageSchemaMismatchError, match="entity_vectors"):
        await engine.start()
    assert not relation_path.exists()


async def test_partial_common_vector_layout_is_ambiguous_before_ddl(tmp_path) -> None:
    from aimlab.sag.core.storage.lancedb_store import LanceDBStore

    vector_dir = tmp_path / "lancedb"
    store = LanceDBStore(str(vector_dir))
    await store.create_declared_table("event_vectors_wide", 16)
    await store.close()
    relation_path = tmp_path / "ambiguous.db"

    with pytest.raises(StorageModeUndeterminedError):
        await DataEngine(
            _config("normal", tmp_path, relation_path, dimensions=16),
            health_check=False,
        ).start()

    assert _tables(relation_path) == set()


async def test_lite_vector_manifest_matches_lite_relation_marker(tmp_path) -> None:
    from aimlab.sag.core.storage.lancedb_store import LanceDBStore

    db_path = tmp_path / "lite.db"
    config = _config("lite", tmp_path, db_path)
    async with DataEngine(config, health_check=False):
        pass

    store = LanceDBStore(str(tmp_path / "lancedb"), storage_mode="lite", embedding_dimensions=16)
    await store.create_declared_table("event_vectors_wide", 16)
    await store.create_declared_table("event_entity_vectors", 128)
    await store.create_declared_table("source_chunks", 16)
    await store.close()

    async with DataEngine(config, health_check=False):
        pass


async def test_direct_vector_store_does_not_inherit_previous_engine_mode(tmp_path) -> None:
    """DataEngine 的 storage_mode 不影响后续直接构造的 Store。"""
    from aimlab.sag.core.storage.lancedb_store import LanceDBStore

    lite_config = _config("lite", tmp_path / "lite", tmp_path / "lite.db")
    async with DataEngine(lite_config, health_check=False):
        pass
    store = LanceDBStore(str(tmp_path / "standalone-normal"))
    await store.bulk_index(
        "entity_vectors",
        [
            {
                "id": "e1",
                "entity_id": "e1",
                "data_source_id": "s1",
                "type": "person",
                "name": "Alice",
                "vector": [0.0] * 16,
            }
        ],
    )
    assert await store.count_documents("entity_vectors") == 1
    await store.close()


async def test_engine_rejects_storage_mode_hot_switch(tmp_path) -> None:
    from aimlab.sag.exceptions import ConfigError

    config = _config("normal", tmp_path, tmp_path / "normal.db")
    engine = DataEngine(config, health_check=False)
    config.storage_mode = "lite"
    with pytest.raises(ConfigError, match="热切换"):
        await engine.start()


async def test_lite_relation_accepts_shared_entity_index(tmp_path) -> None:
    from aimlab.sag.core.storage.lancedb_store import LanceDBStore

    config = _config("lite", tmp_path, tmp_path / "lite.db")
    async with DataEngine(config, health_check=False):
        pass
    store = LanceDBStore(str(tmp_path / "lancedb"))
    await store.create_declared_table("entity_vectors", 16)
    await store.close()

    async with DataEngine(config, health_check=False):
        pass


@pytest.mark.parametrize("provider", ("pgvector", "oceanbase"))
async def test_sql_vector_backends_use_startup_manifest(provider: str) -> None:
    """SQL 向量后端也要在启动阶段校验/创建，不等首次写入。"""
    from aimlab.sag.core.storage.schema import VectorModeState, prepare_vector_schema

    class FakeStore:
        def __init__(self) -> None:
            self.names: set[str] = set()
            self.validated: list[tuple[str, int | None]] = []

        async def schema_table_names(self) -> frozenset[str]:
            return frozenset(self.names)

        async def validate_declared_table(self, name: str, dimensions: int | None) -> None:
            self.validated.append((name, dimensions))

        async def create_declared_table(self, name: str, dimensions: int) -> None:
            self.names.add(name)

    class FakeAdapter:
        def __init__(self) -> None:
            self.provider = provider
            self.store = FakeStore()

        async def schema_object_names(self) -> frozenset[str]:
            return await self.store.schema_table_names()

        async def validate_schema_object(self, name: str, dimensions: int | None) -> None:
            await self.store.validate_declared_table(name, dimensions)

        async def create_schema_object(self, name: str, dimensions: int) -> None:
            await self.store.create_declared_table(name, dimensions)

    adapter = FakeAdapter()
    result = await prepare_vector_schema(
        adapter,
        storage_mode="normal",
        dimensions=16,
        create_missing=True,
    )

    assert result.state is VectorModeState.AMBIGUOUS
    assert adapter.store.names == {
        "entity_vectors",
        "event_vectors_wide",
        "event_entity_vectors",
        "source_chunks",
    }
    assert set(adapter.store.validated) == {
        ("entity_vectors", 16),
        ("event_vectors_wide", 16),
        ("event_entity_vectors", 16),
        ("source_chunks", 16),
    }


async def test_elasticsearch_mapping_uses_existing_logical_index_names() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from aimlab.sag.core.storage.elasticsearch import ElasticsearchClient

    client = object.__new__(ElasticsearchClient)
    client.client = MagicMock()
    client.client.indices.exists = AsyncMock(return_value=True)
    assert await client.index_exists("event_vectors_wide") is True
    client.client.indices.exists.assert_awaited_once_with(index="event_vectors_wide")

    properties = client._mapping_properties("event_vectors_wide", 16)
    assert properties["content_vector"] == {
        "type": "dense_vector",
        "dims": 16,
        "index": True,
        "similarity": "cosine",
    }
    client.index_exists = AsyncMock(return_value=True)
    client.get_mapping = AsyncMock(return_value={"properties": properties})
    await client.validate_declared_index("event_vectors_wide", 16)

    legacy_entity_properties = client._mapping_properties("entity_vectors", 16)
    legacy_entity_properties.update({"id": {"type": "text"}})
    client.get_mapping = AsyncMock(return_value={"properties": legacy_entity_properties})
    await client.validate_declared_index("entity_vectors", 16)

    broken = {**properties}
    broken.pop("data_source_id")
    client.get_mapping = AsyncMock(return_value={"properties": broken})
    with pytest.raises(StorageSchemaMismatchError, match="data_source_id"):
        await client.validate_declared_index("event_vectors_wide", 16)

    chunk_properties = client._mapping_properties("source_chunks", 16)
    assert "raw_content" not in chunk_properties
    assert chunk_properties["references"] == {"type": "keyword"}


@pytest.mark.parametrize("old", ["implicit", "explicit", "search", "disabled", "missing_standard"])
async def test_elasticsearch_rejects_incompatible_text_analysis(old: str) -> None:
    from unittest.mock import AsyncMock

    from aimlab.sag.core.storage.elasticsearch import ElasticsearchClient

    client = object.__new__(ElasticsearchClient)
    properties = client._mapping_properties("source_chunks", 16)
    if old == "implicit":
        properties["content"] = {"type": "text"}
    elif old == "explicit":
        properties["content"]["analyzer"] = "standard"
    elif old == "search":
        properties["content"]["search_analyzer"] = "standard"
    elif old == "disabled":
        properties["content"]["index"] = False
    else:
        del properties["content"]["fields"]["standard"]
    client.index_exists = AsyncMock(return_value=True)
    client.get_mapping = AsyncMock(return_value={"properties": properties})
    with pytest.raises(StorageSchemaMismatchError, match="source_chunks.content"):
        await client.validate_declared_index("source_chunks", 16)


def test_elasticsearch_connection_config_applies_bounded_pool_and_keeps_credentials_out_of_url(
    monkeypatch,
) -> None:
    from aimlab.sag.core.storage import elasticsearch as elasticsearch_module
    from aimlab.sag.core.storage.elasticsearch import ElasticsearchClient, ESConfig

    captured: dict[str, object] = {}

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(elasticsearch_module, "AsyncElasticsearch", FakeClient)

    client = ElasticsearchClient(
        config=ESConfig(
            hosts=["es.internal:9200"],
            username="runtime-user",
            password="secret-value",
            max_connections=7,
            max_retries=2,
        )
    )

    assert client.hosts == ["http://es.internal:9200"]
    assert captured["hosts"] == client.hosts
    assert captured["basic_auth"] == ("runtime-user", "secret-value")
    assert captured["connections_per_node"] == 7
    assert captured["max_retries"] == 2
    assert "secret-value" not in repr(captured["hosts"])


async def test_elasticsearch_vector_search_uses_typed_sdk_parameters() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from aimlab.sag.core.storage.elasticsearch import ElasticsearchClient

    client = object.__new__(ElasticsearchClient)
    client.client = MagicMock()
    hits = [
        {"_id": "hit-1", "_source": {"data_source_id": "source-1"}, "_score": 0.75},
        {"_id": "hit-2", "_source": {"id": "stale"}, "_score": 0.5},
        {"_source": {"id": "legacy"}, "_score": 0.25},
    ]
    client.client.search = AsyncMock(return_value={"hits": {"hits": hits}})

    assert await client.vector_search(
        "event_vectors_wide",
        "content_vector",
        [0.1, 0.2],
        filter_query={"term": {"data_source_id": "source-1"}},
        routing="source-1",
    ) == [
        {"id": "hit-1", "data_source_id": "source-1", "_score": 0.75},
        {"id": "hit-2", "_score": 0.5},
        {"id": "legacy", "_score": 0.25},
    ]
    client.client.search.assert_awaited_once_with(
        index="event_vectors_wide",
        knn={
            "field": "content_vector",
            "query_vector": [0.1, 0.2],
            "k": 10,
            "num_candidates": 100,
            "filter": {"term": {"data_source_id": "source-1"}},
        },
        size=10,
        timeout="300s",
        source_excludes=["vector", "*_vector"],
        routing="source-1",
    )


async def test_elasticsearch_vector_search_includes_vectors_when_explicitly_requested() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from aimlab.sag.core.storage.elasticsearch import ElasticsearchClient

    client = object.__new__(ElasticsearchClient)
    client.client = MagicMock()
    client.client.search = AsyncMock(return_value={"hits": {"hits": []}})

    assert (
        await client.vector_search(
            "event_vectors_wide",
            "content_vector",
            [0.1, 0.2],
            include_vector=True,
        )
        == []
    )
    assert client.client.search.await_args.kwargs["source_excludes"] is None


async def test_elasticsearch_vector_search_caps_num_candidates() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from aimlab.sag.core.storage.elasticsearch import ElasticsearchClient

    client = object.__new__(ElasticsearchClient)
    client.client = MagicMock()
    client.client.search = AsyncMock(return_value={"hits": {"hits": []}})

    assert (
        await client.vector_search(
            "event_vectors_wide",
            "title_vector",
            [0.1, 0.2],
            size=7_280,
        )
        == []
    )
    assert client.client.search.await_args.kwargs["knn"]["num_candidates"] == 10_000


async def test_elasticsearch_adapter_methods_unwrap_and_validate_sdk_responses() -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from aimlab.sag.core.storage.elasticsearch import ElasticsearchClient
    from aimlab.sag.exceptions import StorageError

    client = object.__new__(ElasticsearchClient)
    client.client = MagicMock()
    client._ensure_index_mapping = AsyncMock()
    client.client.index = AsyncMock(return_value=SimpleNamespace(body={"_id": "doc-1"}))
    client.client.get = AsyncMock(return_value=SimpleNamespace(body={"_source": {"value": 1}}))
    client.client.delete = AsyncMock(return_value=SimpleNamespace(body={"result": "deleted"}))

    assert await client.index("items", document={"id": "doc-1", "value": 1}) == {"_id": "doc-1"}
    assert await client.get("items", "doc-1") == {"_source": {"value": 1}}
    assert await client.delete("items", "doc-1") == {"result": "deleted"}

    client.client.get = AsyncMock(return_value=SimpleNamespace(body="invalid"))
    with pytest.raises(StorageError, match="无效响应"):
        await client.get("items", "doc-1")


def test_vector_mappings_match_declared_index_schema_contract() -> None:
    from aimlab.sag.core.storage.elasticsearch import ElasticsearchClient

    dense = {
        "type": "dense_vector",
        "dims": 1024,
        "index": True,
        "similarity": "cosine",
    }
    text = {
        "type": "text",
        "analyzer": "cjk",
        "fields": {"standard": {"type": "text", "analyzer": "standard"}},
    }
    text_keyword = {**text, "fields": {**text["fields"], "keyword": {"type": "keyword"}}}
    expected = {
        "entity_vectors": {
            "entity_id": {"type": "keyword"},
            "source_config_id": {"type": "keyword"},
            "data_source_id": {"type": "keyword"},
            "type": {"type": "keyword"},
            "name": text_keyword,
            "normalized_name": text_keyword,
            "description": text,
            "vector": dense,
            "created_time": {"type": "date"},
        },
        "event_vectors_wide": {
            "event_id": {"type": "keyword"},
            "data_source_id": {"type": "keyword"},
            "generation_id": {"type": "keyword"},
            "source_type": {"type": "keyword"},
            "source_id": {"type": "keyword"},
            "article_id": {"type": "keyword"},
            "conversation_id": {"type": "keyword"},
            "parent_id": {"type": "keyword"},
            "level": {"type": "integer"},
            "type": {"type": "keyword"},
            "priority": {"type": "keyword"},
            "status": {"type": "keyword"},
            "rank": {"type": "integer"},
            "chunk_id": {"type": "keyword"},
            "reference": {"type": "object", "enabled": False},
            "extra_data": {"type": "object", "enabled": False},
            "title": text_keyword,
            "summary": text,
            "content": text,
            "title_vector": dense,
            "content_vector": dense,
            "category": {"type": "keyword"},
            "tags": {"type": "keyword"},
            "keywords": {"type": "object", "enabled": False},
            "entity_ids": {"type": "keyword"},
            "entity_types": {"type": "keyword"},
            "start_time": {"type": "date"},
            "end_time": {"type": "date"},
            "created_time": {"type": "date"},
        },
        "event_entity_vectors": {
            "event_id": {"type": "keyword"},
            "entity_id": {"type": "keyword"},
            "data_source_id": {"type": "keyword"},
            "generation_id": {"type": "keyword"},
            "source_config_id": {"type": "keyword"},
            "source_type": {"type": "keyword"},
            "source_id": {"type": "keyword"},
            "article_id": {"type": "keyword"},
            "conversation_id": {"type": "keyword"},
            "parent_id": {"type": "keyword"},
            "level": {"type": "integer"},
            "description": text_keyword,
            "vector": dense,
            "created_time": {"type": "date"},
        },
        "source_chunks": {
            "chunk_id": {"type": "keyword"},
            "source_id": {"type": "keyword"},
            "data_source_id": {"type": "keyword"},
            "generation_id": {"type": "keyword"},
            "rank": {"type": "integer"},
            "heading": text_keyword,
            "content": text,
            "heading_vector": dense,
            "content_vector": dense,
            "chunk_type": {"type": "keyword"},
            "content_length": {"type": "integer"},
            "references": {"type": "keyword"},
            "created_time": {"type": "date"},
            "updated_time": {"type": "date"},
        },
    }

    assert {
        name: ElasticsearchClient._mapping_properties(name, 1024) for name in expected
    } == expected


def test_sql_vector_table_names_are_not_rewritten_by_mode() -> None:
    from aimlab.sag.core.storage.oceanbase_store import _table_ident as oceanbase_table
    from aimlab.sag.core.storage.pgvector_store import _table_ident as pgvector_table

    assert pgvector_table("entity_vectors") == "entity_vectors"
    assert oceanbase_table("event_vectors_wide") == "event_vectors_wide"


def test_boolean_sequences_are_not_misclassified_as_vectors() -> None:
    from aimlab.sag.core.storage.lancedb_store import _is_vector as is_lancedb_vector
    from aimlab.sag.core.storage.pgvector_store import _is_vector as is_pgvector_vector

    booleans = [True] * 16
    assert is_lancedb_vector(booleans) is False
    assert is_pgvector_vector(booleans) is False
    assert is_lancedb_vector([0.0] * 16) is True
    assert is_pgvector_vector([0.0] * 16) is True


def test_short_pgvector_embeddings_require_a_declared_vector_field() -> None:
    from aimlab.sag.core.storage.pgvector_store import _col_type

    assert _col_type([0.25] * 8, declared=True) == "vector(8)"
    assert _col_type([0.25] * 8) == "jsonb"
    assert _col_type([True], declared=True) == "jsonb"


async def test_vector_concurrent_create_is_rescanned_and_validated() -> None:
    from aimlab.sag.core.storage.schema import prepare_vector_schema

    class RacingStore:
        def __init__(self) -> None:
            self.names: set[str] = set()
            self.validated: set[str] = set()

        async def schema_table_names(self) -> frozenset[str]:
            return frozenset(self.names)

        async def create_declared_table(self, name: str, dimensions: int) -> None:
            self.names.add(name)
            raise RuntimeError(f"table {name} already exists")

        async def validate_declared_table(self, name: str, dimensions: int | None) -> None:
            self.validated.add(name)

    class Adapter:
        provider = "pgvector"

        def __init__(self) -> None:
            self.store = RacingStore()

        async def schema_object_names(self) -> frozenset[str]:
            return await self.store.schema_table_names()

        async def validate_schema_object(self, name: str, dimensions: int | None) -> None:
            await self.store.validate_declared_table(name, dimensions)

        async def create_schema_object(self, name: str, dimensions: int) -> None:
            await self.store.create_declared_table(name, dimensions)

    adapter = Adapter()
    result = await prepare_vector_schema(
        adapter,
        storage_mode="normal",
        dimensions=16,
        create_missing=True,
    )
    assert not result.missing_objects
    assert adapter.store.validated == adapter.store.names


async def test_vector_create_does_not_swallow_unrelated_error() -> None:
    from aimlab.sag.core.storage.schema import prepare_vector_schema

    class BrokenStore:
        async def schema_table_names(self) -> frozenset[str]:
            return frozenset()

        async def create_declared_table(self, name: str, dimensions: int) -> None:
            raise RuntimeError("permission denied")

    class Adapter:
        provider = "pgvector"

        async def schema_object_names(self) -> frozenset[str]:
            return await BrokenStore().schema_table_names()

        async def validate_schema_object(self, name: str, dimensions: int | None) -> None:
            del name, dimensions

        async def create_schema_object(self, name: str, dimensions: int) -> None:
            await BrokenStore().create_declared_table(name, dimensions)

    with pytest.raises(RuntimeError, match="permission denied"):
        await prepare_vector_schema(
            Adapter(),
            storage_mode="normal",
            dimensions=16,
            create_missing=True,
        )


def test_oceanbase_reflects_ordered_keys_without_trusting_ddl_fragments() -> None:
    from unittest.mock import Mock

    from aimlab.sag.db.schema import _fk_signature, _oceanbase_keys

    connection = Mock()
    connection.execute.side_effect = [
        [
            ("article", "unique", 0, "data_source_id"),
            ("article", "unique", 0, "document_id"),
            ("section", "unique", 1, "article_id"),
        ],
        [
            ("article", "fk", "data_source_id", "source", "id", "RESTRICT", "CASCADE"),
            ("article", "fk", "tenant", "source", "tenant", "RESTRICT", "CASCADE"),
        ],
    ]
    indexes, foreign = _oceanbase_keys(connection, frozenset({"article", "section"}))
    assert indexes["article"] == [
        {"name": "unique", "unique": True, "column_names": ["data_source_id", "document_id"]}
    ]
    assert indexes["section"][0]["unique"] is False
    assert not foreign["section"]
    assert _fk_signature(foreign["article"][0]) == (
        ("data_source_id", "tenant"),
        "source",
        ("id", "tenant"),
        "RESTRICT",
        "CASCADE",
    )
