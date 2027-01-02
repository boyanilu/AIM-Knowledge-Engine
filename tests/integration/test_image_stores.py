"""One publication and precision contract across disposable image backends."""

import os
from array import array
from contextlib import closing
from urllib.parse import quote
from uuid import uuid4

import pytest

from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    InfinityVectorConfig,
    LanceDBVectorConfig,
    MilvusVectorConfig,
    OceanBaseConnectionConfig,
    OceanBaseVectorConfig,
    ParadeDBVectorConfig,
    PgVectorConfig,
    PostgresConnectionConfig,
    QdrantVectorConfig,
)
from aimlab.sag.core.storage.remote_backend import make_backend
from aimlab.sag.multimodal import (
    IMAGE_TABLE_NAME,
    ImageIndex,
    ImageIndexDimensionMismatch,
    ImageScope,
)

pytestmark = pytest.mark.integration


_HTTP_CONFIGS = {
    "milvus": MilvusVectorConfig,
    "qdrant": QdrantVectorConfig,
    "infinity": InfinityVectorConfig,
}


@pytest.fixture(
    params=["lancedb", "pgvector", "elasticsearch", "oceanbase", "paradedb", *_HTTP_CONFIGS]
)
def reopen(request, tmp_path):
    """Server tests require explicit loopback ports and disposable databases."""
    backend = request.param
    if backend == "lancedb":
        yield lambda: ImageIndex.open(LanceDBVectorConfig(path=str(tmp_path / "images")))
        return
    if backend in _HTTP_CONFIGS:
        port_key = f"SAG_TEST_IMAGE_{backend.upper()}_PORT"
        if not (port := os.getenv(port_key)):
            pytest.skip(f"set {port_key} for the disposable {backend} service")
        remote = _HTTP_CONFIGS[backend](
            url=f"http://127.0.0.1:{int(port)}",
            namespace="devimages",
            generation="aim_vectors_" + uuid4().hex,
        )
        try:
            yield lambda: ImageIndex.open(remote)
        finally:
            with closing(make_backend(remote)) as client:
                client.drop(IMAGE_TABLE_NAME)
        return
    if backend == "paradedb":
        if not (port := os.getenv("SAG_TEST_IMAGE_PARADEDB_PORT")):
            pytest.skip("set SAG_TEST_IMAGE_PARADEDB_PORT for a disposable ParadeDB database")
        parade = ParadeDBVectorConfig(
            connection=PostgresConnectionConfig(
                host="127.0.0.1",
                port=int(port),
                database=os.environ["SAG_TEST_IMAGE_PARADEDB_DATABASE"],
                user=os.environ["SAG_TEST_IMAGE_PARADEDB_USER"],
                password=os.environ["SAG_TEST_IMAGE_PARADEDB_PASSWORD"],
            )
        )
        yield lambda: ImageIndex.open(parade)
        return
    if backend == "elasticsearch":
        if not (port := os.getenv("SAG_TEST_IMAGE_ES_PORT")):
            pytest.skip("set SAG_TEST_IMAGE_ES_PORT for the disposable Elasticsearch service")
        from elasticsearch import Elasticsearch

        es = ElasticsearchVectorConfig(hosts=[f"http://127.0.0.1:{int(port)}"])
        name = "aim_vectors_" + uuid4().hex
        try:
            yield lambda: ImageIndex.open(es, generation=name)
        finally:
            with Elasticsearch(es.hosts) as client:
                client.indices.delete(index=f"{name}-document_images", ignore_unavailable=True)
        return
    if backend == "oceanbase":
        if not (port := os.getenv("SAG_TEST_IMAGE_OB_PORT")):
            pytest.skip("set SAG_TEST_IMAGE_OB_PORT for a disposable OceanBase database")
        ob = OceanBaseVectorConfig(
            connection=OceanBaseConnectionConfig(
                host="127.0.0.1",
                port=int(port),
                database=os.environ["SAG_TEST_IMAGE_OB_DATABASE"],
                user=os.environ["SAG_TEST_IMAGE_OB_USER"],
                password=os.environ["SAG_TEST_IMAGE_OB_PASSWORD"],
            )
        )
        yield lambda: ImageIndex.open(ob)
        return
    if not (port := os.getenv("SAG_TEST_IMAGE_PG_PORT", os.getenv("SAG_UPGRADE_PG_PORT"))):
        pytest.skip("set SAG_TEST_IMAGE_PG_PORT for the disposable PostgreSQL service")
    pg = PgVectorConfig(
        connection=PostgresConnectionConfig(
            host="127.0.0.1",
            port=int(port),
            database=os.getenv("SAG_TEST_IMAGE_PG_DATABASE", "sag_upgrade"),
            user=os.getenv("SAG_TEST_IMAGE_PG_USER", "sag_isolation"),
            password=os.getenv("SAG_TEST_IMAGE_PG_PASSWORD", "local-test-only"),
        )
    )
    yield lambda: ImageIndex.open(pg)


def test_publication_filter_precision_and_replay(reopen):
    # Deliberately duplicate the display ID and the revision across sources.
    doc = uuid4().hex
    publication = ("source'" + doc, doc, "v2/+新版?&#")
    parked = (publication[0], doc, None)
    other = ("other" + doc, doc, publication[2])
    key = ("dir's assets", "fig-甲.png")
    vector = [0.3123456789, -0.4567890123, 0, 1.2345678e-9]
    query = [1.0, 0, 0, 0]

    def row(pub, path=key[1], values=None):
        suffix = "?publication=" + quote(pub[2], safe="") if pub[2] else ""
        return {
            "id": f"{doc}:{path}",
            "source_id": pub[0],
            "document_id": doc,
            "assets_dir": key[0],
            "image_path": path,
            "image_url": f"/images/{quote(path)}{suffix}",
            "vector": query if values is None else values,
            "input_fingerprint": "digest",
        }

    index = reopen()
    try:
        active = row(publication, values=vector)
        index.merge(parked, 4, [row(parked)])
        index.merge(other, 4, [row(other)])
        index.merge(publication, 4, [active, row(publication, "stale.png")])
        index.merge(publication, 4, [active])
        index = reopen()
        assert index.dimensions(strict=True) == 4
        with pytest.raises(ImageIndexDimensionMismatch):
            index.search([1, 0])
        scope = ImageScope(
            document_ids=(doc,),
            publications_by_source={publication[0]: (publication[2],), other[0]: ("other",)},
            assets=(key, ("other.assets", "stale.png")),
        )
        [match] = index.search(query, scope=scope, top_k=1)
        assert match["image_url"] == active["image_url"] and match["source_id"] == publication[0]
        assert match["score"] == pytest.approx(0.5644, abs=0.0001)
        assert not index.search(query, scope=ImageScope(publications_by_source={}))
        assert not list(index.rows(ImageScope(document_ids=())))
        [exported] = index.rows(scope, columns=("vector",))
        assert exported == {"vector": array("f", vector).tolist()}

        keep = {key: "digest"}
        fresh = (key[0], "fresh.png")
        index.merge(publication, 4, [row(publication, fresh[1])], replace=True, keep=keep)
        assert not index.verify(publication, 4, {**keep, fresh: "digest"})
        index.delete_obsolete(publication, {key: "old-digest", fresh: "digest"})
        assert not index.verify(publication, 4, keep)
        index.delete_stale(publication, {})
        assert not list(index.rows(ImageScope(publication=publication)))
        assert not index.verify(parked, 4, keep)
        index.delete_source(publication[0])
        assert not index.verify(other, 4, keep)
    finally:
        index.delete_documents([doc])
    assert not list(reopen().rows(ImageScope(document_ids=(doc,))))


@pytest.mark.parametrize("reopen", ["paradedb", *_HTTP_CONFIGS], indirect=True)
def test_replacement_retains_one_directory_when_two_assets_share_a_url(reopen):
    doc = uuid4().hex
    publication = ("source-" + doc, doc, "live")
    shared = {
        "id": f"{doc}:figure.png",
        "source_id": publication[0],
        "document_id": doc,
        "image_path": "figure.png",
        "image_url": f"/{doc}/figure.png?publication=live",
        "input_fingerprint": "same",
        "vector": [1, 0, 0, 0],
    }
    index = reopen()
    try:
        index.merge(publication, 4, [{**shared, "assets_dir": d} for d in ("left", "right")])
        keep = {("left", "figure.png"): "same"}
        index.merge(publication, 4, [], replace=True, keep=keep)
        assert not reopen().verify(publication, 4, keep)
    finally:
        index.delete_documents([doc])


def test_upload_recovery_ranks_matching_assets_with_a_shared_display_id(reopen):
    doc = uuid4().hex
    sources = ["near-" + doc, "upload-" + doc]
    scope = ImageScope(publications_by_source=dict.fromkeys(sources, ("live",)))
    index = reopen()
    try:
        for source, vector in zip(sources, ([1, 0, 0, 0], [0, 1, 0, 0]), strict=True):
            row = {
                "id": f"{doc}:figure.png",
                "source_id": source,
                "document_id": doc,
                "assets_dir": "book.assets",
                "image_path": "figure.png",
                "image_url": f"/{source}/figure.png?publication=live",
                "input_fingerprint": source,
                "vector": vector,
            }
            index.merge((source, doc, "live"), 4, [row])
        [hit] = index.search(
            [1, 0, 0, 0],
            scope=scope,
            top_k=1,
            fingerprint_match=lambda row: row["input_fingerprint"] == sources[1],
        )
        assert hit["source_id"] == sources[1]
        assert hit["recall_origin"] == "fingerprint"
    finally:
        index.delete_documents([doc])
