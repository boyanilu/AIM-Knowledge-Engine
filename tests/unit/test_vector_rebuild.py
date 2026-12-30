"""Rebuild, count and verification follow one set of publication predicates."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from aimlab.sag.config import EmbeddingConfig, EngineConfig, LLMConfig
from aimlab.sag.core.adapters import AdapterRegistry, registry
from aimlab.sag.db.models import (
    Entity,
    EventEntity,
    SAGDataSourceManifest,
    SAGSourceManifest,
    SourceChunk,
    SourceEvent,
)
from aimlab.sag.db.schema import create_missing_relation_tables
from aimlab.sag.exceptions import StorageError, StorageModeError
from aimlab.sag.vector_rebuild import (
    VectorRebuildReader,
    count_published_vectors,
    open_vector_rebuild,
    vector_count,
    verify_published_vectors,
)


@pytest.fixture
async def sessions():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        await create_missing_relation_tables(engine, "normal")
        factory = async_sessionmaker(engine)
        async with factory.begin() as session:
            session.add(
                SAGSourceManifest(
                    data_source_id="owner",
                    source_id="doc",
                    source_type="ARTICLE",
                    active_generation_id="active",
                    operation_id="op",
                    fence_scope="doc",
                    fence_token=1,
                    status="ready",
                )
            )
            for key, owner, document, generation in (
                ("a", "owner", "doc", "active"),
                ("b", "owner", "legacy", None),
                ("c", "owner", "doc", "stale"),
                ("d", "owner", "doc", None),
                ("e", "other", "legacy", None),
                ("f", "owner", "outside", None),
            ):
                session.add(
                    SourceChunk(
                        id=key,
                        data_source_id=owner,
                        source_type="ARTICLE",
                        source_id=document,
                        generation_id=generation,
                        content=key,
                    )
                )
            for key, generation, status in (
                ("live", "active", "OPEN"),
                ("old", "stale", "OPEN"),
                ("deleted", "active", "DELETED"),
            ):
                session.add(
                    SourceEvent(
                        id=key,
                        source_id="doc",
                        source_type="ARTICLE",
                        data_source_id="owner",
                        generation_id=generation,
                        title="Rotor",
                        summary="Summary",
                        content="Body",
                        status=status,
                        start_time=datetime(2025, 1, 2),
                        article_id="doc",
                        level=1,
                        keywords=["RPM"],
                        references=["a"],
                        extra_data={"tags": ["sensor"]},
                    )
                )
                session.add(
                    Entity(
                        id=f"entity-{key}",
                        data_source_id="owner",
                        entity_type_id="topic",
                        type="topic",
                        name="Speed",
                        normalized_name=f"speed-{key}",
                    )
                )
                session.add(EventEntity(id=f"link-{key}", event_id=key, entity_id=f"entity-{key}"))
        yield factory
    finally:
        await engine.dispose()


async def test_published_reader_uses_visible_rows_and_resume_keys(sessions):
    reader = VectorRebuildReader(sessions, "owner", document_ids=["doc", "legacy"])
    counts = await reader.counts()
    assert counts == {"chunks": 2, "events": 1, "entities": 1, "event_entities": 1}
    assert vector_count(counts) == 8
    assert reader.checkpoint_key("chunks") == "source_chunk"
    assert [[row.id for row in page] async for page in reader.batches("chunks", batch_size=1)] == [
        ["a"],
        ["b"],
    ]
    assert [row.id async for page in reader.batches("chunks", after="a") for row in page] == ["b"]
    [event] = [row async for page in reader.batches("events") for row in page]
    assert event.payload["entity_ids"] == ["entity-live"]
    assert event.payload["entity_types"] == ["topic"]
    assert event.payload["reference"] == {"ids": ["a"]}
    assert event.payload["keywords"] == {"extracted": ["RPM"]}
    assert event.payload["tags"] == ["sensor"]
    [link] = [row async for page in reader.batches("event_entities") for row in page]
    assert (link.event_title, link.entity_name, link.payload["generation_id"]) == (
        "Rotor",
        "Speed",
        "active",
    )

    empty = VectorRebuildReader(sessions, "owner", document_ids=[])
    assert vector_count(await empty.counts()) == 0
    many = VectorRebuildReader(
        sessions, "owner", document_ids=["doc", "legacy'", *map(str, range(1200))]
    )
    assert (await many.counts())["chunks"] == 1
    async with sessions.begin() as session:
        session.add(SAGDataSourceManifest(data_source_id="owner", active=False))
    assert vector_count(await reader.counts()) == 0


async def test_private_import_keeps_search_filters_and_relation_context(sessions):
    private = VectorRebuildReader(sessions, "owner", document_ids=None)
    published = VectorRebuildReader(sessions, "owner", document_ids=["doc"])
    for kind in ("events", "event_entities"):
        [live] = [item async for page in published.batches(kind) for item in page]
        rows = {
            item.id: item async for page in private.batches(kind, batch_size=1) for item in page
        }
        assert rows[live.id] == live
        assert live.payload["article_id"] == "doc" and live.payload["level"] == 1
        if kind == "events":
            assert live.payload["start_time"] == "2025-01-02T00:00:00"
            assert live.payload["entity_ids"] == ["entity-live"]


async def test_rebuild_payload_can_be_written_with_its_own_id(sessions, tmp_path):
    from aimlab.sag.config import LanceDBVectorConfig
    from aimlab.sag.core.adapters.defaults import LanceDBVectorStore
    from aimlab.sag.storage import VectorRecord

    reader = VectorRebuildReader(sessions, "owner", document_ids=["doc"])
    vector = [1.0] + [0.0] * 15
    store = LanceDBVectorStore(LanceDBVectorConfig(path=str(tmp_path)), embedding_dimensions=16)
    try:
        for kind, fields in (
            ("chunks", ("heading_vector", "content_vector")),
            ("events", ("title_vector", "content_vector")),
            ("entities", ("vector",)),
            ("event_entities", ("vector",)),
        ):
            [row] = [item async for page in reader.batches(kind) for item in page]
            record = VectorRecord(row.id, row.payload, dict.fromkeys(fields, vector))
            name = reader.collection(kind)
            for write in (store.insert_many, store.upsert):
                assert (await write(name, [record])).succeeded_ids == (row.id,)
            [saved] = await store.get_many(name, [row.id])
            assert saved.id == row.id and saved.payload["data_source_id"] == "owner"
            if kind == "chunks":
                assert saved.payload["content"] == row.payload["content"]
        await reader.verify(store, dimensions=None)
    finally:
        await store.close()


@pytest.mark.parametrize("dimensions", [1, None])
async def test_candidate_verification_checks_each_returned_record(sessions, dimensions):
    reader = VectorRebuildReader(sessions, "owner", document_ids=["legacy"])
    row = {"id": "b", "data_source_id": "owner", "heading_vector": [1.0], "content_vector": [1.0]}

    class Store:
        async def validate_schema_object(self, name, dimensions):
            assert name == "source_chunks" and dimensions is None
            return 1

        async def read_vector_batches(self, name, fields, *, ids, data_source_id, batch_size):
            assert (name, list(ids), data_source_id) == ("source_chunks", ["b"], "owner")
            yield SimpleNamespace(to_pylist=lambda: [row])

    await reader.verify(Store(), dimensions=dimensions)
    for invalid in (None, [float("nan")], [0.0], [0.5, 0.5]):
        row["heading_vector"] = invalid
        with pytest.raises(StorageError, match="Invalid chunks"):
            await reader.verify(Store(), dimensions=dimensions)
    row["heading_vector"] = [1.0]
    row["data_source_id"] = "other"
    with pytest.raises(StorageError, match="Missing or misrouted chunks"):
        await reader.verify(Store(), dimensions=dimensions)


def _config(tmp_path, mode="normal"):
    return EngineConfig(
        data_dir=str(tmp_path),
        storage_mode=mode,
        llm=LLMConfig(model="offline", api_key="unused"),
        embedding=EmbeddingConfig(model="offline", schema_dimensions=16),
    )


async def test_lite_rebuild_is_rejected_before_opening_storage(tmp_path, monkeypatch):
    config = _config(tmp_path, "lite")
    monkeypatch.setattr("aimlab.sag.vector_rebuild.build_storage", Mock(side_effect=AssertionError))
    with pytest.raises(StorageModeError, match="normal"):
        async with open_vector_rebuild(config):
            pytest.fail("lite mode cannot use the normal vector layout")
    with pytest.raises(StorageModeError, match="normal"):
        await count_published_vectors(config, "owner", ["doc"])
    with pytest.raises(StorageModeError, match="normal"):
        await verify_published_vectors(config, None, [])


@pytest.mark.parametrize("provider", ["pgvector", "paradedb"])
async def test_empty_workspace_checks_complete_candidate_schema(tmp_path, provider):
    from aimlab.sag.config import ParadeDBVectorConfig, PgVectorConfig, PostgresConnectionConfig
    from aimlab.sag.core.storage.index_schemas import MODE_INDEX_NAMES
    from aimlab.sag.exceptions import StorageInitializationRequiredError, StorageSchemaMismatchError

    config = _config(tmp_path)
    vector_config = ParadeDBVectorConfig if provider == "paradedb" else PgVectorConfig
    config.vector = vector_config(
        connection=PostgresConnectionConfig(user="stub", password="", database="stub")
    )
    adapters = AdapterRegistry()
    required = MODE_INDEX_NAMES["normal"]
    widths = {}

    async def validate(name, dimensions):
        if widths[name] != dimensions:
            raise StorageSchemaMismatchError(name)
        return dimensions

    def create_store(**kwargs):
        store = registry.create_vector_store(provider, **kwargs)
        store._client = SimpleNamespace(
            schema_table_names=AsyncMock(return_value=frozenset(widths)),
            validate_declared_table=validate,
        )
        return store

    adapters.register("vector", provider, create_store)
    for present in ((), required[:-1]):
        widths.update(dict.fromkeys(present, 16))
        with pytest.raises(StorageInitializationRequiredError) as missing:
            await verify_published_vectors(config, None, [], adapters=adapters)
        assert set(missing.value.missing_objects) == set(required) - widths.keys()
    widths[required[-1]] = 8
    with pytest.raises(StorageSchemaMismatchError, match=required[-1]):
        await verify_published_vectors(config, None, [], adapters=adapters)
    widths[required[-1]] = 16
    await verify_published_vectors(config, None, [], adapters=adapters)


@pytest.mark.parametrize("hook", [None, "close", "aclose"])
async def test_rebuild_supports_optional_embedding_cleanup(tmp_path, hook):
    embedding = SimpleNamespace(generate=AsyncMock(), batch_generate=AsyncMock())
    cleanup = AsyncMock() if hook == "aclose" else Mock(return_value=None)
    if hook:
        setattr(embedding, hook, cleanup)
    adapters = AdapterRegistry()
    adapters.register("embedding", "openai", lambda **kwargs: embedding)
    async with open_vector_rebuild(_config(tmp_path), adapters=adapters) as target:
        assert target.embedding_client is embedding
        cleanup.assert_not_called()
    if hook == "aclose":
        cleanup.assert_awaited_once_with()
    elif hook:
        cleanup.assert_called_once_with()
