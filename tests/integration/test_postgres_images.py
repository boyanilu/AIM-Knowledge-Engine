"""Upgrade real AIM LanceDB image tables in disposable PostgreSQL databases."""

import os
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from threading import Barrier
from urllib.parse import quote
from uuid import uuid4

import lancedb
import pyarrow as pa
import pytest

from aimlab.sag.config import PgVectorConfig, PostgresConnectionConfig
from aimlab.sag.exceptions import DatabaseError
from aimlab.sag.multimodal import (
    IMAGE_BATCH_SIZE,
    ImageIndex,
    ImageIndexDimensionMismatch,
    ImageScope,
)
from aimlab.sag.multimodal.postgres import PgImageStore

pytestmark = pytest.mark.integration
_SOURCE = "reader's library"
_DOCUMENT = "manual' %_"
_ACTIVE = (_SOURCE, _DOCUMENT, "v2/+新版?&#")
_OLD = (_SOURCE, _DOCUMENT, None)
_DIR = "图纸's.assets"


def test_connection_failure_is_retryable_and_does_not_expose_server_details(monkeypatch):
    import psycopg2

    def unavailable(**kwargs):
        raise psycopg2.OperationalError("private hostname and user")

    monkeypatch.setattr(psycopg2, "connect", unavailable)
    store = PgImageStore(
        PostgresConnectionConfig(
            host="127.0.0.1", port=5432, user="fixture", password="fixture", database="unused"
        )
    )
    with pytest.raises(DatabaseError) as failure:
        store.dimensions()
    assert failure.value.retryable
    assert failure.value.provider == "pgvector"
    assert "private hostname" not in str(failure.value.to_dict())


@pytest.fixture
def new_generation():
    port = os.getenv("SAG_UPGRADE_PG_PORT")
    if not port:
        pytest.skip("set SAG_UPGRADE_PG_PORT for the disposable PostgreSQL service")
    import psycopg2
    from psycopg2 import sql

    params = {
        "host": "127.0.0.1",
        "port": int(port),
        "user": "sag_isolation",
        "password": "local-test-only",
    }
    with (
        closing(psycopg2.connect(dbname="sag_upgrade", **params)) as admin,
        admin.cursor() as ddl,
        ExitStack() as cleanup,
    ):
        admin.autocommit = True

        def create():
            name = f"sag_images_{uuid4().hex}"
            database = sql.Identifier(name)
            ddl.execute(sql.SQL("CREATE DATABASE {}").format(database))
            cleanup.callback(ddl.execute, sql.SQL("DROP DATABASE {} WITH (FORCE)").format(database))
            config = PgVectorConfig(connection=PostgresConnectionConfig(database=name, **params))
            conn = cleanup.enter_context(closing(psycopg2.connect(dbname=name, **params)))
            conn.autocommit = True
            return config, cleanup.enter_context(conn.cursor())

        yield create


def test_retired_generation_cleanup_is_scoped_to_the_base_database(new_generation):
    first, probe = new_generation()
    other, _ = new_generation()
    owner = PgImageStore(first.connection)
    unrelated = PgImageStore(other.connection)
    assert not owner.register_generation(f"sag_missing_{uuid4().hex}")
    assert owner.generation_databases() == []
    name = other.connection.database
    assert owner.register_generation(name) and owner.register_generation(name)
    assert owner.generation_databases() == [name]
    assert unrelated.generation_databases() == []
    # A different database reusing the old name must not be a deletion target.
    probe.execute("UPDATE document_image_generations SET database_oid = 0")
    assert owner.generation_databases() == []


def _legacy(path, rows, *, fingerprints=True):
    # Freeze the application's old Arrow layout independently of the new schema builder.
    fields = [
        (name, pa.string())
        for name in (
            "id",
            "source_id",
            "document_id",
            "assets_dir",
            "image_path",
            "image_url",
            "caption",
            "heading",
        )
    ]
    fields.append(("vector", pa.list_(pa.float32(), len(rows[0]["vector"]))))
    if fingerprints:
        fields.append(("input_fingerprint", pa.string()))
    data = pa.Table.from_pylist(rows, schema=pa.schema(fields))
    return lancedb.connect(str(path)).create_table("document_images", data=data)


def _row(publication, path, *, directory=_DIR, vector=None):
    source, doc, revision = publication
    url = f"/api/v1/sources/{quote(source, safe='')}/assets/{quote(directory, safe='')}"
    url += f"/images/{quote(path, safe='/')}"
    if revision:
        url += f"?publication={quote(revision, safe='')}"
    return {
        "id": f"{doc}:{path}",
        "source_id": source,
        "document_id": doc,
        "assets_dir": directory,
        "image_path": path,
        "image_url": url,
        "caption": "Rotor's 100% view",
        "heading": None,
        "input_fingerprint": "hash'1",
        "vector": vector or [1.0, 0.0, 0.0],
    }


def _hnsw(probe):
    probe.execute(
        "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() "
        "AND tablename = 'document_images' AND indexdef LIKE '% USING hnsw %'"
    )
    return bool(probe.fetchall())


def test_full_precision_migration_scopes_and_empty_restart(tmp_path, new_generation):
    config, probe = new_generation()
    width = 2560
    query = [1.0] + [0.0] * (width - 1)
    vector = [0.3123456789, -0.4567890123] + [0.0] * (width - 3) + [1.2345678e-9]
    # Same display ID across revisions and directories. The URL exceeds a btree tuple.
    path = "/".join(chr(0x4E00 + i) * 50 for i in range(7)) + "/a's %_图.png"
    current = {**_row(_ACTIVE, path, vector=vector), "heading": "4.1 压力图"}
    parked = (_SOURCE, _DOCUMENT, "parked")
    other = ("other", _DOCUMENT, _ACTIVE[2])
    rows = [
        current,
        _row(_OLD, path, vector=query),
        _row(parked, path, vector=query),
        _row(other, path, vector=query),
        _row(_ACTIVE, path, directory="other.assets", vector=query),
        _row(_ACTIVE, "different.png", directory="other.assets", vector=query),
    ]
    table = _legacy(tmp_path, rows)
    original = table.to_arrow().to_pylist()
    index = ImageIndex.open(config)
    assert index.migrate_lance(tmp_path) == len(rows)
    assert index.dimensions() == width and not _hnsw(probe)
    assert sorted(index.rows(ImageScope()), key=lambda r: r["image_url"]) == sorted(
        original, key=lambda r: r["image_url"]
    )

    key = (_DIR, path)
    urls = {key: current["image_url"]}
    exported = index.exportable_vectors(_ACTIVE, width, {key: "hash'1"}, urls)
    assert exported == {key: array("f", vector).tolist()}
    scope = ImageScope(
        publications_by_source={_SOURCE: (_ACTIVE[2],), "other": ("parked",)},
        assets=(key, ("other.assets", "different.png")),
        row_ids=(current["id"],),
    )
    [hit] = index.search(query, scope=scope, top_k=1)
    assert hit["image_url"] == current["image_url"]
    assert index.search(query, scope=ImageScope(publications_by_source={})) == []

    # A rebuilt generation can hold the same asset at a different width.
    rebuilt, _ = new_generation()
    base = PgImageStore(config.connection)
    assert base.database_exists(rebuilt.connection.database)
    assert not base.database_exists(rebuilt.connection.database + "'")
    replacement = ImageIndex.open(rebuilt)
    replacement.merge(_ACTIVE, 3, [_row(_ACTIVE, path)])
    index.delete_source(_SOURCE)
    assert list(index.rows(ImageScope(), columns=("source_id",))) == [{"source_id": "other"}]
    index.delete_documents([_DOCUMENT])
    reopened = ImageIndex.open(config)
    assert reopened.migrate_lance(tmp_path) == 0
    assert reopened.dimensions() == width and not list(reopened.rows(ImageScope()))
    assert not replacement.verify(_ACTIVE, 3, {key: "hash'1"})
    backup = lancedb.connect(str(tmp_path)).open_table("document_images")
    assert backup.version == table.version and backup.to_arrow().to_pylist() == original


def test_pre_fingerprint_rows_are_searchable_but_not_reusable(tmp_path, new_generation):
    config, probe = new_generation()
    old = _row(_OLD, "a.png")
    active = _row(_ACTIVE, "a.png")
    _legacy(tmp_path, [old, active], fingerprints=False)
    index = ImageIndex.open(config)
    assert index.migrate_lance(tmp_path) == 2 and _hnsw(probe)
    [hit] = index.search([1, 0, 0], scope=ImageScope(publication=_OLD))
    assert hit["image_url"] == old["image_url"] and hit["input_fingerprint"] is None
    assert index.reusable_fingerprints(_OLD, 3) == {}
    with pytest.raises(ImageIndexDimensionMismatch):
        index.search([1, 0])

    key = (_DIR, "a.png")
    keep = {key: "hash'1"}
    index.merge(_ACTIVE, 3, [active, _row(_ACTIVE, "stale.png")])
    moved = {**active, "image_url": "/new" + active["image_url"]}
    index.merge(_ACTIVE, 3, [moved])
    index.merge(_ACTIVE, 3, [moved])
    assert not index.verify(_ACTIVE, 3, keep, expected_urls={key: moved["image_url"]}, batch=True)
    assert len(list(index.rows(ImageScope(publication=_ACTIVE)))) == 2
    fresh = _row(_ACTIVE, "fresh.png")
    index.merge(_ACTIVE, 3, [fresh], replace=True, keep=keep)
    # A failed insert after DELETE must leave the original publication intact.
    with pytest.raises(ValueError):
        index.merge(_ACTIVE, 3, [{**active, "caption": "bad\x00text"}], replace=True)
    assert not index.verify(_ACTIVE, 3, {**keep, (_DIR, "fresh.png"): "hash'1"})
    index.delete_obsolete(_ACTIVE, {key: "outdated", (_DIR, "fresh.png"): "hash'1"})
    assert not index.verify(_ACTIVE, 3, keep)
    index.delete_stale(_ACTIVE, {("wrong.assets", "a.png"): "", (_DIR, "b.png"): ""})
    assert list(index.rows(ImageScope(), columns=("image_url",))) == [
        {"image_url": old["image_url"]}
    ]


def test_failed_batch_rolls_back_and_concurrent_retries_copy_once(tmp_path, new_generation):
    config, probe = new_generation()
    rows = [_row(_ACTIVE, f"{i}.png") for i in range(IMAGE_BATCH_SIZE + 1)]
    table = _legacy(tmp_path, [*rows, {**rows[0], "id": "duplicate"}])
    with pytest.raises(DatabaseError) as failure:
        ImageIndex.open(config).migrate_lance(tmp_path)
    assert failure.value.details == {"sqlstate": "23505"}
    assert not failure.value.retryable
    assert "duplicate" not in str(failure.value)
    probe.execute("SELECT to_regclass('document_images')")
    assert probe.fetchone() == (None,)
    assert table.count_rows() == len(rows) + 1
    table.delete("id = 'duplicate'")
    start = Barrier(2, timeout=15)

    def retry():
        index = ImageIndex.open(config)
        start.wait()
        return index.migrate_lance(tmp_path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(retry) for _ in range(2)]
        assert sorted(job.result() for job in jobs) == [0, len(rows)]
    actual = ImageIndex.open(config).rows(ImageScope(), columns=("id",))
    assert sorted(row["id"] for row in actual) == sorted(row["id"] for row in rows)
