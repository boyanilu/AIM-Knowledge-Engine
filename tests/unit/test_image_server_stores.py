"""Guard the remote image adapters without requiring a running server."""

from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    OceanBaseConnectionConfig,
    OceanBaseVectorConfig,
    PgVectorConfig,
    PostgresConnectionConfig,
)
from aimlab.sag.multimodal import (
    ImageIndex,
    ImageIndexInputError,
    ImageIndexSchemaMismatch,
    ImageIndexStorageError,
    ImageScope,
)
from aimlab.sag.multimodal.elasticsearch import ESImageStore, _mapping


@pytest.mark.parametrize(
    "config",
    (
        ElasticsearchVectorConfig(),
        OceanBaseVectorConfig(
            connection=OceanBaseConnectionConfig(user="test", password="", database="test")
        ),
    ),
)
def test_remote_image_guards_run_before_connecting(config):
    with pytest.raises(ImageIndexInputError):
        ImageIndex.open(config, generation="*")
    index = ImageIndex.open(config, generation="images_new")
    with pytest.raises(ImageIndexInputError, match="projection"):
        list(index.rows(ImageScope(), columns=("private",)))
    with pytest.raises(ImageIndexInputError, match="explicit scope"):
        index.store.delete(ImageScope(), keep=())
    with pytest.raises(ImageIndexInputError, match="PostgreSQL"):
        index.register_generation("images_new")


@pytest.mark.parametrize("vector", [[1e-100, 0.0], [1e90, 0.0], [2e-23] * 4, [1e19] * 4])
def test_image_query_validates_float32_before_search(vector):
    store = Mock()
    store.nearest.return_value = []
    with pytest.raises(ImageIndexInputError):
        ImageIndex(store).search(vector)
    store.nearest.assert_not_called()


def test_generation_registration_uses_the_configured_base(monkeypatch):
    config = PgVectorConfig(
        connection=PostgresConnectionConfig(user="test", password="", database="original")
    )
    index = ImageIndex.open(config)
    register = Mock(return_value=False)
    monkeypatch.setattr(index.store, "register_generation", register)
    with pytest.raises(ImageIndexInputError):
        index.register_generation("*")
    assert not index.register_generation("images_new")
    register.assert_called_once_with("images_new")


def test_elasticsearch_rejects_damaged_schema_and_incomplete_deletion(monkeypatch):
    store = ESImageStore(ElasticsearchVectorConfig())
    client = Mock()
    monkeypatch.setattr(store, "_client", lambda: nullcontext(client))
    mapping = _mapping(3)
    mapping["properties"]["vector"]["element_type"] = "float"
    client.indices.get_mapping.return_value = {store.index: {"mappings": mapping}}
    client.delete_by_query.return_value = {"total": 2, "deleted": 1}
    with pytest.raises(ImageIndexStorageError):
        store.delete(ImageScope(source_ids=("source",)))
    mapping["properties"].pop("publication_key")
    with pytest.raises(ImageIndexSchemaMismatch):
        store.dimensions(strict=True)
    client.indices.create.assert_not_called()


def test_oceanbase_strict_read_distinguishes_missing_from_inaccessible(monkeypatch):
    import pymysql

    from aimlab.sag.core.storage import runtime
    from aimlab.sag.exceptions import DatabaseError

    index = ImageIndex.open(
        OceanBaseVectorConfig(
            connection=OceanBaseConnectionConfig(user="test", password="", database="test")
        )
    )
    cursor = Mock()
    cursor.__iter__ = lambda self: iter(())
    client = Mock()
    client.cursor.return_value = nullcontext(cursor)
    monkeypatch.setattr(runtime, "mysql_connect", lambda config: nullcontext(client))
    cursor.execute.side_effect = [None, pymysql.ProgrammingError(1146, "missing")]
    assert index.dimensions(strict=True) is None
    cursor.execute.side_effect = [None, pymysql.OperationalError(1142, "private detail")]
    with pytest.raises(DatabaseError) as error:
        index.dimensions(strict=True)
    assert "private detail" not in str(error.value)


def test_elasticsearch_partial_write_does_not_prune_existing_publication(monkeypatch):
    from elasticsearch import helpers

    store = ESImageStore(ElasticsearchVectorConfig())
    client = Mock()
    monkeypatch.setattr(store, "_client", lambda: nullcontext(client))
    client.indices.get_mapping.return_value = {store.index: {"mappings": _mapping(2)}}
    monkeypatch.setattr(helpers, "bulk", Mock(side_effect=TimeoutError))
    with pytest.raises(TimeoutError):
        ImageIndex(store).merge(("source", "doc", "v2"), 2, [_image_row("a.png")], replace=True)
    client.delete_by_query.assert_not_called()


def _image_row(path):
    return {
        "id": f"doc:{path}",
        "source_id": "source",
        "document_id": "doc",
        "assets_dir": "book.assets",
        "image_path": path,
        "image_url": f"/{path}?publication=v2",
        "vector": [1, 0],
    }


@pytest.mark.parametrize(
    ("statuses", "retryable"),
    [((201, 400), False), ((429, 400), False), ((429, 503), True)],
)
def test_elasticsearch_bulk_retry_requires_all_failures_to_be_transient(
    monkeypatch, statuses, retryable
):
    from elastic_transport import ObjectApiResponse
    from elasticsearch import Elasticsearch

    from aimlab.sag.exceptions import DatabaseError

    index = ImageIndex.open(ElasticsearchVectorConfig())
    monkeypatch.setattr(index.store, "_dimension", lambda client: 2)
    body = {"items": [{"index": {"status": status}} for status in statuses]}
    bulk = Mock(return_value=ObjectApiResponse(meta=Mock(), body=body))
    monkeypatch.setattr(Elasticsearch, "bulk", bulk)
    with pytest.raises(DatabaseError) as error:
        index.merge(("source", "doc", "v2"), 2, [_image_row("a.png"), _image_row("b.png")])
    assert error.value.retryable is retryable
