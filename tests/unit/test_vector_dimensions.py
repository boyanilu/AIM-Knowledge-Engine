"""Read-only inspection uses physical schema even when the model has changed."""

import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from aimlab.sag import EngineConfig
from aimlab.sag.config import ElasticsearchVectorConfig, EmbeddingConfig, LLMConfig
from aimlab.sag.core.storage.index_schemas import MODE_INDEX_NAMES
from aimlab.sag.exceptions import StorageError, StorageSchemaMismatchError
from aimlab.sag.storage import (
    InfinityVectorConfig,
    LanceDBInspection,
    MilvusVectorConfig,
    ParadeDBVectorConfig,
    PostgresConnectionConfig,
    QdrantVectorConfig,
    build_storage,
    inspect_lancedb_indexes,
    inspect_vector_dimensions,
    sqlite_has_content,
)


def _config(path, vector=None):
    return EngineConfig(
        storage_mode="normal",
        data_dir=str(path),
        vector=vector,
        llm=LLMConfig(api_key="offline", model="offline"),
        embedding=EmbeddingConfig(model="offline", schema_dimensions=32),
    )


async def test_inspect_dimensions_never_provisions_or_repairs_local_tables(tmp_path):
    root = tmp_path / "empty"
    config = _config(root)
    assert not await inspect_vector_dimensions(config)
    assert not root.exists()

    storage = build_storage(config)
    try:
        first, *others = MODE_INDEX_NAMES["normal"]
        await storage.vector.create_schema_object(first, 16)
        with pytest.raises(StorageSchemaMismatchError):
            await inspect_vector_dimensions(config)
        assert await storage.vector.schema_object_names() == {first}
        for name in others:
            await storage.vector.create_schema_object(name, 16)
    finally:
        await storage.aclose()
    before = {path: path.stat().st_mtime_ns for path in root.rglob("*") if path.is_file()}
    assert await inspect_vector_dimensions(config) == {16}
    assert inspect_lancedb_indexes(root / "lancedb") == LanceDBInspection(frozenset({16}), False)
    with pytest.raises(StorageSchemaMismatchError):
        inspect_lancedb_indexes(root / "lancedb", max_dimensions=8)
    assert before == {path: path.stat().st_mtime_ns for path in root.rglob("*") if path.is_file()}


async def test_inspection_refuses_to_recreate_a_missing_lancedb_catalog(tmp_path, monkeypatch):
    import lancedb

    root = tmp_path / "lancedb"
    for name in MODE_INDEX_NAMES["normal"]:
        (root / f"{name}.lance" / "_versions").mkdir(parents=True)
    monkeypatch.setattr(lancedb, "__version__", "0.34.0")
    connect = Mock()
    monkeypatch.setattr(lancedb, "connect", connect)
    with pytest.raises(StorageSchemaMismatchError, match="catalog"):
        await inspect_vector_dimensions(_config(tmp_path))
    connect.assert_not_called()
    assert not (root / "__manifest").exists()
    (root / "__manifest" / "_versions").mkdir(parents=True)
    with pytest.raises(StorageSchemaMismatchError, match="catalog"):
        inspect_lancedb_indexes(root)
    connect.assert_not_called()


def test_image_only_lance_index_is_counted_unless_explicitly_excluded(tmp_path):
    import lancedb
    import pyarrow as pa

    from aimlab.sag.multimodal import IMAGE_TABLE_NAME, ImageIndex

    root = tmp_path / "images"
    schema = ImageIndex.lance_table_schema(2)
    table = lancedb.connect(str(root)).create_table(IMAGE_TABLE_NAME, schema=schema)
    table.add(pa.Table.from_pylist([{"id": "keep", "vector": [1.0, 0.0]}], schema=schema))
    assert inspect_lancedb_indexes(root) == LanceDBInspection(frozenset({2}), True)
    assert inspect_lancedb_indexes(root, include_images=False) == LanceDBInspection(
        frozenset(), False
    )
    with pytest.raises(StorageSchemaMismatchError):
        inspect_lancedb_indexes(root, max_dimensions=1)
    (root / "unmanaged.lance").mkdir()
    with pytest.raises(StorageSchemaMismatchError, match="Unrecognized"):
        inspect_lancedb_indexes(root)
    assert table.count_rows() == 1


@pytest.mark.parametrize("wal", [False, True])
def test_sqlite_content_handles_escaped_paths_and_fails_closed_on_partial_schema(tmp_path, wal):
    root = tmp_path / "partial # % 中文"
    db = root / "sag.db"
    assert not sqlite_has_content(root)
    assert not root.exists()
    root.mkdir()
    with closing(sqlite3.connect(db)) as conn:
        if wal:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE source_chunk(id TEXT)")
        with pytest.raises(StorageError):
            sqlite_has_content(root)
        for name in ("source_event", "entity", "event_entity", "article", "kb_document"):
            conn.execute(f'CREATE TABLE "{name}"(id TEXT)')
        assert not sqlite_has_content(root)
        conn.execute("INSERT INTO kb_document VALUES ('shadow')")
        assert not sqlite_has_content(root)
        conn.commit()
        assert sqlite_has_content(root)
    before = db.read_bytes()
    assert sqlite_has_content(root)
    assert db.read_bytes() == before
    assert list(root.iterdir()) == [db]


def test_closed_wal_snapshot_rejects_an_intervening_writer(tmp_path, monkeypatch):
    path = tmp_path / "sag.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE source_chunk(id TEXT)")
        db.execute("INSERT INTO source_chunk VALUES ('old')")
        db.commit()

    connect = sqlite3.connect
    with closing(connect(path)) as writer:

        def start_writer(database, **kwargs):
            reader = connect(database, **kwargs)
            writer.execute("INSERT INTO source_chunk VALUES ('new')")
            writer.commit()
            return reader

        monkeypatch.setattr(sqlite3, "connect", start_writer)
        with pytest.raises(StorageError, match="changed"):
            sqlite_has_content(tmp_path)


@pytest.mark.parametrize(
    "backend",
    [
        ElasticsearchVectorConfig(),
        ParadeDBVectorConfig(
            connection=PostgresConnectionConfig(user="test", password="", database="vectors"),
            index_language="zh",
        ),
        MilvusVectorConfig(url="http://localhost:19530", index_language="zh"),
        QdrantVectorConfig(url="http://localhost:6333"),
        InfinityVectorConfig(url="http://localhost:23820", index_language="zh"),
    ],
    ids=["elasticsearch", "paradedb", "milvus", "qdrant", "infinity"],
)
async def test_inspect_dimensions_refuses_partial_or_disappearing_server_indexes(
    tmp_path, monkeypatch, backend
):
    config = _config(tmp_path, backend)
    names = MODE_INDEX_NAMES["normal"]
    vector = SimpleNamespace(
        schema_object_names=AsyncMock(return_value=set()),
        validate_schema_object=AsyncMock(return_value=16),
        close=AsyncMock(),
    )
    factory = Mock(return_value=vector)
    monkeypatch.setattr("aimlab.sag.core.resources.registry.create_vector_store", factory)

    assert not await inspect_vector_dimensions(config)
    assert config.language == "en"
    assert factory.call_args.kwargs.get("language") == getattr(backend, "index_language", None)
    vector.schema_object_names.return_value = {names[0]}
    with pytest.raises(StorageSchemaMismatchError):
        await inspect_vector_dimensions(config)
    vector.schema_object_names.return_value = set(names)
    vector.validate_schema_object.side_effect = (16, None)
    with pytest.raises(StorageSchemaMismatchError):
        await inspect_vector_dimensions(config)
    vector.validate_schema_object.side_effect = (16, 16, 32, 16)
    assert await inspect_vector_dimensions(config) == {16, 32}
    assert vector.close.await_count == 4
    assert all(call.args[1] is None for call in vector.validate_schema_object.await_args_list)
