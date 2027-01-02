"""Guard the remote image adapters without requiring a running server."""

from contextlib import closing, nullcontext
from unittest.mock import Mock

import pytest

from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    OceanBaseConnectionConfig,
    OceanBaseVectorConfig,
    PgVectorConfig,
    PostgresConnectionConfig,
    QdrantVectorConfig,
)
from aimlab.sag.core.adapters.models import Filter, VectorHit, VectorRecord
from aimlab.sag.core.storage.remote_backend import RemoteBackend
from aimlab.sag.exceptions import StorageSchemaMismatchError
from aimlab.sag.multimodal import (
    IMAGE_TABLE_NAME,
    ImageIndex,
    ImageIndexInputError,
    ImageIndexSchemaMismatch,
    ImageIndexStorageError,
    ImageScope,
)
from aimlab.sag.multimodal._remote import digest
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


@pytest.fixture
def remote_images(monkeypatch):
    config = QdrantVectorConfig(url="http://127.0.0.1:1", namespace="test_owner")
    client = Mock(spec=RemoteBackend)
    client.dimensions.return_value = 2
    factory = Mock(return_value=client)
    monkeypatch.setattr("aimlab.sag.multimodal.remote_store.make_backend", factory)
    return config, client, factory


def test_collection_image_guards_and_generation_ownership(remote_images):
    config, client, factory = remote_images
    generation = "aim_vectors_" + "1" * 32
    for invalid in ("*", "images_new", generation + "_extra"):
        with pytest.raises(ImageIndexInputError):
            ImageIndex.open(config, generation=invalid)
    pinned = config.model_copy(update={"generation": generation})
    with pytest.raises(ImageIndexInputError):
        ImageIndex.open(pinned, generation="aim_vectors_" + "2" * 32)
    index = ImageIndex.open(config, generation=generation)
    with pytest.raises(ImageIndexInputError, match="explicit scope"):
        index.store.delete(ImageScope(), keep=())
    with pytest.raises(ImageIndexInputError, match="projection"):
        list(index.rows(ImageScope(), columns=("identity_key",)))
    assert not index.search([1, 0], scope=ImageScope(publications_by_source={}))
    assert not list(index.rows(ImageScope(row_ids=())))
    factory.assert_not_called()
    name = f"test_owner_{generation}__document_images"
    client.collection_names.return_value = [
        name,
        "another_" + name,
        name + "_staged",
        name.replace("1", "z"),
        f"test_owner_{generation}__entity_vectors",
        "test_owner__document_images",
    ]
    assert index.generation_names() == [generation]
    factory.assert_called_once_with(pinned, language="zh")
    client.close.assert_called_once()


def test_collection_images_filter_before_ranking_and_close_abandoned_export(remote_images):
    config, client, _ = remote_images
    index = ImageIndex.open(config)
    client.search.return_value = [VectorHit("internal-id", 0.6, {"id": "display"})]
    scope = ImageScope(
        publications_by_source={"source": ("v2",), "other": ("v3",)},
        assets=(("dir", "a.jpg"), ("other-dir", "b.jpg")),
    )
    [hit] = index.search([1, 0], scope=scope, top_k=1)
    assert hit["id"] == "display" and hit["score"] == 0.2
    table, query = client.search.call_args.args
    assert table == IMAGE_TABLE_NAME and query.limit == 1
    assert query.filters == Filter.all(
        Filter.one_of(
            "publication_key",
            [digest("source", "publication=v2"), digest("other", "publication=v3")],
        ),
        Filter.one_of("asset_key", [digest("dir", "a.jpg"), digest("other-dir", "b.jpg")]),
    )
    client.close.assert_called_once()
    client.reset_mock()
    client.scan.return_value = iter([VectorRecord("key", {"id": "display"}, {})])
    with closing(index.rows(scope, columns=("id",))) as rows:
        assert next(rows) == {"id": "display"}
        client.close.assert_not_called()
    assert not client.scan.call_args.kwargs["include_vectors"]
    client.close.assert_called_once()


def test_collection_image_replacement_retains_only_the_requested_asset(remote_images):
    config, client, _ = remote_images
    index = ImageIndex.open(config)
    # The same display ID, file, URL and fingerprint are shared across directories.
    client.scan.return_value = iter(
        VectorRecord(
            directory,
            {**_image_row("a.png"), "assets_dir": directory, "input_fingerprint": "same"},
            {"vector": [1, 0]},
        )
        for directory in ("left", "right")
    )
    index.merge(("source", "doc", "v2"), 2, [], replace=True, keep={("left", "a.png"): "same"})
    client.delete_filtered.assert_called_once_with(
        IMAGE_TABLE_NAME,
        Filter.all(
            Filter.one_of("publication_key", [digest("source", "publication=v2")]),
            Filter.one_of("document_key", [digest("doc")]),
            Filter.negate(Filter.one_of("asset_key", [digest("left", "a.png")])),
        ),
    )


def test_collection_images_do_not_prune_after_failed_publication(remote_images):
    config, client, _ = remote_images
    index = ImageIndex.open(config)
    client.publish.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        index.merge(("source", "doc", "v2"), 2, [_image_row("a.png")], replace=True)
    [record] = client.write.call_args.args[1]
    assert record.id == digest("source", "doc", "book.assets", "a.png", "publication=v2")
    assert record.payload["id"] == "doc:a.png"
    client.delete_filtered.assert_not_called()
    client.close.assert_called_once()
    client.reset_mock()
    client.dimensions.side_effect = StorageSchemaMismatchError("invalid schema")
    with pytest.raises(ImageIndexSchemaMismatch):
        index.dimensions(strict=True)
    client.close.assert_called_once()


def test_elasticsearch_patch_retires_only_previous_ids_of_the_submitted_asset(monkeypatch):
    from elasticsearch import helpers

    store = ESImageStore(ElasticsearchVectorConfig())
    client = Mock()
    monkeypatch.setattr(store, "_client", lambda: nullcontext(client))
    client.indices.get_mapping.return_value = {store.index: {"mappings": _mapping(2)}}
    client.delete_by_query.return_value = {"total": 0, "deleted": 0}
    writes = []
    monkeypatch.setattr(helpers, "bulk", lambda client, actions, **kw: writes.extend(actions))
    index = ImageIndex(store)
    original = _image_row("a.png")
    updated = {**original, "image_url": "/new" + original["image_url"]}
    for row in (original, updated):
        index.merge(("source", "doc", "v2"), 2, [row])
    assert writes[0]["_id"] == writes[1]["_id"]
    assert writes[1]["_source"]["image_url"] == updated["image_url"]
    query = client.delete_by_query.call_args.kwargs["query"]["bool"]
    assert query["filter"] == [
        {"terms": {"publication_key": [digest("source", "publication=v2")]}},
        {"terms": {"document_key": [digest("doc")]}},
        {"terms": {"asset_key": [digest("book.assets", "a.png")]}},
    ]
    assert query["must_not"] == [{"terms": {"identity_key": [writes[1]["_id"]]}}]


def test_oceanbase_image_patch_removes_only_the_exact_asset(monkeypatch):
    from aimlab.sag.multimodal import oceanbase

    store = oceanbase.OceanBaseImageStore(
        OceanBaseConnectionConfig(user="test", password="", database="test")
    )
    cursor = Mock()
    monkeypatch.setattr(store, "_transaction", lambda: nullcontext(cursor))
    monkeypatch.setattr(oceanbase, "_dimension", lambda cursor: 2)
    insert = Mock()
    monkeypatch.setattr(oceanbase, "_insert", insert)
    row = _image_row("a.png")
    ImageIndex(store).merge(("source", "doc", "v2"), 2, [row])
    statement, params = cursor.execute.call_args.args
    assert "DELETE FROM document_images" in statement
    assert params == [
        digest("source", "publication=v2"),
        digest("doc"),
        digest("book.assets", "a.png"),
    ]
    insert.assert_called_once_with(cursor, [row])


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
