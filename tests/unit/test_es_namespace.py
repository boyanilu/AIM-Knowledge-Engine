"""Elasticsearch resolves logical names only at the SDK boundary."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from aimlab.sag.config import ElasticsearchVectorConfig
from aimlab.sag.core.adapters.defaults import ESVectorStore
from aimlab.sag.core.storage import elasticsearch as es
from aimlab.sag.exceptions import StorageError, ValidationError
from aimlab.sag.multimodal import ImageIndex
from aimlab.sag.storage import VectorRecord


@pytest.mark.parametrize("namespace", ["", "bad,*", "a/b", "-bad", "A", "a" * 65])
def test_namespace_must_be_a_single_generation(namespace):
    with pytest.raises(ValidationError):
        ElasticsearchVectorConfig(namespace=namespace)


async def test_namespace_covers_schema_routing_and_partition_deletion(monkeypatch):
    config = ElasticsearchVectorConfig(namespace="aim_vectors_abcd")
    logical = "entity_vectors"
    physical = f"{config.namespace}-{logical}"
    assert ImageIndex.open(config).store.index == f"{config.namespace}-document_images"
    assert ImageIndex.open(config, generation="other").store.index == "other-document_images"

    client = MagicMock()
    monkeypatch.setattr(es, "AsyncElasticsearch", lambda **_: client)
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
