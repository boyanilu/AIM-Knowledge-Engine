"""Elasticsearch resolves logical names only at the SDK boundary."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from aimlab.sag.config import ElasticsearchVectorConfig
from aimlab.sag.core.adapters.defaults import ESVectorStore
from aimlab.sag.core.storage import elasticsearch as es
from aimlab.sag.exceptions import (
    StorageError,
    StorageSchemaMismatchError,
    ValidationError,
    VectorSyncError,
)
from aimlab.sag.multimodal import ImageIndex
from aimlab.sag.storage import VectorQuery, VectorRecord


@pytest.fixture
def client(monkeypatch):
    sdk = MagicMock()
    monkeypatch.setattr(es, "AsyncElasticsearch", lambda **_: sdk)
    return sdk


def test_elasticsearch_normalizes_only_the_http_scheme(monkeypatch):
    hosts = ["HTTPS://Es:9200/PathA", "HtTp://Es:9201/PathB", "Es:9202"]
    expected = ["https://Es:9200/PathA", "http://Es:9201/PathB", "Es:9202"]
    assert ElasticsearchVectorConfig(hosts=hosts).hosts == expected
    sdk = MagicMock()
    monkeypatch.setattr(es, "AsyncElasticsearch", sdk)
    es.ElasticsearchClient(es.ESConfig(hosts=hosts, scheme="https"))
    assert sdk.call_args.kwargs["hosts"] == [*expected[:2], "https://Es:9202"]


@pytest.mark.parametrize("namespace", ["", "bad,*", "a/b", "-bad", "A", "a" * 65])
def test_namespace_must_be_a_single_generation(namespace):
    with pytest.raises(ValidationError):
        ElasticsearchVectorConfig(namespace=namespace)


async def test_namespace_covers_schema_routing_and_partition_deletion(monkeypatch, client):
    config = ElasticsearchVectorConfig(namespace="aim_vectors_abcd")
    logical = "entity_vectors"
    physical = f"{config.namespace}-{logical}"
    assert ImageIndex.open(config).store.index == f"{config.namespace}-document_images"
    assert ImageIndex.open(config, generation="other").store.index == "other-document_images"

    bulk = AsyncMock(return_value=(1, []))
    monkeypatch.setattr("elasticsearch.helpers.async_bulk", bulk)
    client.indices.exists = AsyncMock(side_effect=lambda *, index: index == physical)
    mapping = es.ElasticsearchClient._mapping_properties(logical, 16)
    client.indices.get_mapping = AsyncMock(
        return_value={physical: {"mappings": {"properties": mapping}}}
    )
    client.indices.refresh = AsyncMock(return_value={"_shards": {"failed": 0}})
    client.search = AsyncMock(return_value={"hits": {"hits": []}})
    client.delete_by_query = AsyncMock(
        return_value={
            "timed_out": False,
            "failures": [],
            "version_conflicts": 0,
            "deleted": 1,
            "total": 1,
        }
    )
    client.count = AsyncMock(return_value={"count": 0, "_shards": {"failed": 0}})
    client.close = AsyncMock()

    store = ESVectorStore(config)
    try:
        assert await store.schema_object_names() == {logical}
        assert await store.validate_schema_object(logical, None) == 16
        item = VectorRecord("r1", {"data_source_id": "source"}, {"vector": [1.0] * 16})
        assert (await store.upsert(logical, [item])).success_count == 1
        action = bulk.await_args.args[1][0]
        assert (action["_index"], action["_routing"]) == (physical, "source")
        await store.publish([logical, "source_chunks"])
        client.indices.refresh.assert_awaited_once_with(
            index=f"{physical},{config.namespace}-source_chunks"
        )
        await store.get_many(logical, ["r1"])
        assert client.search.await_args.kwargs["index"] == physical
        receipts = await store.delete_partition("source")
        assert [receipt.deleted_rows for receipt in receipts] == [1, None, None, None]
        for call in (client.indices.refresh, client.delete_by_query, client.count):
            assert call.await_args.kwargs["index"] == physical
        with pytest.raises(StorageError):
            await store.validate_schema_object(logical, 32)
        with pytest.raises(StorageError):
            await store._raw().index_exists("entity_vectors,*")
    finally:
        await store.close()


@pytest.mark.parametrize("damage", ["_source", "name.keyword", "vector", "data_source_id"])
async def test_es_rejects_incompatible_read_or_filter_mapping(client, damage):
    store = ESVectorStore(ElasticsearchVectorConfig())
    props = es.ElasticsearchClient._mapping_properties("entity_vectors", 4)
    mapping = {"properties": props}
    if damage == "_source":
        mapping["_source"] = {"enabled": False}
    elif damage == "name.keyword":
        del props["name"]["fields"]["keyword"]
    elif damage == "vector":
        props["vector"]["element_type"] = "byte"
    else:
        props["data_source_id"]["normalizer"] = "foldcase"
    client.indices.exists = AsyncMock(return_value=True)
    client.indices.get_mapping = AsyncMock(return_value={"entity_vectors": {"mappings": mapping}})
    with pytest.raises(StorageSchemaMismatchError, match=damage):
        await store.validate_schema_object("entity_vectors", 4)


async def test_es_requires_scalar_scope_ids_on_write_and_query(client):
    store = ESVectorStore(ElasticsearchVectorConfig())
    client.indices.exists = AsyncMock(return_value=True)
    props = es.ElasticsearchClient._mapping_properties("source_chunks", 4)
    client.indices.get_mapping = AsyncMock(
        return_value={"source_chunks": {"mappings": {"properties": props}}}
    )
    for field, option in (
        ("generation_id", {"null_value": "active"}),
        ("data_source_id", {"ignore_above": 1}),
    ):
        props[field] = {"type": "keyword", **option}
        with pytest.raises(StorageSchemaMismatchError, match=field):
            await store.validate_schema_object("source_chunks", 4)
        props[field] = {"type": "keyword"}

    record = VectorRecord("r", {"source_id": ["s0", "s17"]}, {"content_vector": [1.0] * 4})
    with pytest.raises(StorageError, match="source_id"):
        await store._raw()._ensure_index_mapping("source_chunks", [record.payload])
    client.search = AsyncMock(
        return_value={"hits": {"hits": [{"_id": "r", "_source": record.payload}]}}
    )
    with pytest.raises(StorageError):
        await store.query("source_chunks", VectorQuery())


async def test_es_source_filters_must_retain_all_declared_fields(client):
    store = ESVectorStore(ElasticsearchVectorConfig())
    props = es.ElasticsearchClient._mapping_properties("source_chunks", 4)
    props["debug_extra"] = {"type": "keyword"}
    source = {"includes": ["*id", "head*", "content*", "chunk*", "rank", "references", "*time"]}
    mapping = {"properties": props, "_source": source}
    client.indices.exists = AsyncMock(return_value=True)
    client.indices.get_mapping = AsyncMock(return_value={"source_chunks": {"mappings": mapping}})
    source["excludes"] = ["debug_*"]
    assert await store.validate_schema_object("source_chunks", 4) == 4
    source["excludes"] = ["*_vector"]
    with pytest.raises(StorageSchemaMismatchError, match="content_vector"):
        await store.validate_schema_object("source_chunks", 4)
    mapping["_source"] = {"includes": ["data_source_id"]}
    with pytest.raises(StorageSchemaMismatchError, match="content_vector"):
        await store.validate_schema_object("source_chunks", 4)


async def test_es_waits_for_width_before_first_write_and_allows_later_nulls(client, monkeypatch):
    store = ESVectorStore(ElasticsearchVectorConfig())
    client.indices.exists = AsyncMock(return_value=False)
    client.indices.create = AsyncMock()
    bulk = AsyncMock(return_value=(1, []))
    monkeypatch.setattr("elasticsearch.helpers.async_bulk", bulk)
    empty = VectorRecord("a", {"heading_vector": None}, {})
    assert (await store.upsert("source_chunks", [empty])).failure_count == 1
    client.indices.create.assert_not_awaited()
    bulk.assert_not_awaited()

    row = VectorRecord("b", {}, {"content_vector": [1.0] * 4})
    assert (await store.upsert("source_chunks", [row])).success_count == 1
    mapping = client.indices.create.await_args.kwargs["mappings"]
    assert mapping["properties"]["content_vector"]["dims"] == 4
    client.indices.exists.return_value = True
    client.indices.get_mapping = AsyncMock(return_value={"source_chunks": {"mappings": mapping}})
    reopened = ESVectorStore(ElasticsearchVectorConfig())
    assert (await reopened.upsert("source_chunks", [empty])).success_count == 1


async def test_es_does_not_confirm_publication_or_absence_from_partial_results(client):
    store = ESVectorStore(ElasticsearchVectorConfig())
    failed = {"_shards": {"failed": 1}}
    client.indices.refresh = AsyncMock(return_value=failed)
    with pytest.raises(VectorSyncError):
        await store.publish(["source_chunks"])
    client.search = AsyncMock(return_value={**failed, "hits": {"hits": []}})
    with pytest.raises(StorageError):
        await store.delete("source_chunks", ["a"])
    client.search.return_value = {"timed_out": True, "hits": {"hits": []}}
    with pytest.raises(StorageError):
        await store.query(
            "source_chunks", VectorQuery(vector=[1.0] * 4, vector_field="content_vector")
        )
