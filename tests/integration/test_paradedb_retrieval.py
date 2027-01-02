"""Real pg_search checks on random tables in an explicitly selected local test database.

Set SAG_TEST_PARADEDB_{PORT,DATABASE,USER,PASSWORD}. Use a disposable database
ending in _test or _smoke with the vector and pg_search extensions installed.
"""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy.exc import DBAPIError

from aimlab.sag.config import ParadeDBVectorConfig, PgVectorConfig, PostgresConnectionConfig
from aimlab.sag.core.adapters import Filter, VectorQuery, VectorRecord
from aimlab.sag.core.adapters.defaults import ParadeDBVectorStoreAdapter, PgVectorStoreAdapter
from aimlab.sag.core.storage import paradedb_store, pgvector_store
from aimlab.sag.core.storage.repositories.event_repository import EventVectorRepository
from aimlab.sag.exceptions import StorageSchemaMismatchError

pytestmark = pytest.mark.integration


@pytest.fixture
async def parade(monkeypatch, request):
    prefix = "SAG_TEST_PARADEDB_"
    if not os.getenv(prefix + "PORT"):
        pytest.skip("set SAG_TEST_PARADEDB_PORT to enable the pg_search integration tests")
    database = os.environ[prefix + "DATABASE"]
    if not re.fullmatch(r"[a-z][a-z0-9_]*_(?:smoke|test)", database):
        pytest.fail("ParadeDB integration tests require an isolated _smoke or _test database")
    connection = PostgresConnectionConfig(
        host="127.0.0.1",
        port=int(os.environ[prefix + "PORT"]),
        user=os.environ[prefix + "USER"],
        password=os.environ[prefix + "PASSWORD"],
        database=database,
    )
    if getattr(request, "param", "paradedb") == "pgvector":
        store = PgVectorStoreAdapter(
            PgVectorConfig(connection=connection), embedding_dimensions=2560
        )
    else:
        store = ParadeDBVectorStoreAdapter(
            ParadeDBVectorConfig(connection=connection), embedding_dimensions=2560, language="zh-CN"
        )
    table = f"test_{uuid4().hex}"
    monkeypatch.setattr(pgvector_store, "_table_ident", lambda _: table)
    monkeypatch.setattr(paradedb_store, "_table_ident", lambda _: table)
    try:
        yield store
    finally:
        try:
            await store._raw().delete_index(table)
        finally:
            await store.close()


@pytest.mark.parametrize(
    ("collection", "fields"),
    [
        ("event_vectors_wide", ("title", "summary", "content")),
        ("entity_vectors", ("normalized_name", "name", "description")),
    ],
)
async def test_chinese_bm25_preserves_punctuation_and_weighted_field_order(
    parade, collection, fields
) -> None:
    await parade.create_schema_object(collection, 2560)
    records = []
    for field in fields:
        payload = {name: "材料" if name == field else "运动" for name in fields}
        payload["data_source_id"] = "visible"
        records.append(VectorRecord(field, payload))
    # Preserve equal document frequencies across all three fields. Visibility
    # filtering excludes this row from hits, but BM25 still counts it in IDF.
    hidden = VectorRecord("hidden", {**dict.fromkeys(fields, "材料"), "data_source_id": "other"})
    result = await parade.insert_many(collection, [*records, hidden])
    assert not result.failed_items
    await parade.close()
    assert await parade.validate_schema_object(collection, None) == 2560
    request = VectorQuery(
        text="试验材料: (3-6 kg/m²) + '测量'",
        text_fields=(fields[0] + "^3", fields[1] + "^2", fields[2]),
        filters=Filter.eq("data_source_id", "visible"),
    )
    hits = await parade.query(collection, request)
    assert tuple(hit.id for hit in hits) == fields
    assert hits[0].score > hits[1].score > hits[2].score > 0


async def test_failed_bm25_creation_rolls_back_and_reopening_checks_tokenizer(
    parade, monkeypatch
) -> None:
    collection = "source_chunks"
    with monkeypatch.context() as patch:
        patch.setattr(paradedb_store, "_tokenizer_for", lambda _: "missing_tokenizer")
        with pytest.raises(DBAPIError):
            await parade.create_schema_object(collection, 2560)
    assert not await parade._raw().index_exists(collection)

    await parade.create_schema_object(collection, 2560)
    with monkeypatch.context() as patch:
        patch.setattr(paradedb_store, "_tokenizer_for", lambda _: "default")
        with pytest.raises(StorageSchemaMismatchError):
            await parade.validate_schema_object(collection, 2560)
    assert await parade.validate_schema_object(collection, 2560) == 2560


@pytest.mark.parametrize("parade", ["pgvector", "paradedb"], indirect=True)
async def test_event_entities_and_utc_overlap_are_applied_before_ranking(parade) -> None:
    collection = "event_vectors_wide"
    await parade.create_schema_object(collection, 2560)
    nearest = [1.0] + [0.0] * 2559
    weaker = list(reversed(nearest))
    entity = "e'1"
    cases = [
        ("target", "A", ["other", entity], "2026-01-02T08:30:00+08:00", None),
        ("prefix", "A", [entity + "0"], "2026-01-02T00:30:00+08:00", None),
        ("interval", "A", None, "2026-01-01T21:00:00Z", "2026-01-02T08:15:00+08:00"),
        ("external", "B", [entity], "2026-01-02T00:30:00Z", None),
    ]
    rows = [
        VectorRecord(
            rid,
            {
                "event_id": rid,
                "data_source_id": source,
                "entity_ids": entities,
                "start_time": start,
                "end_time": end,
                "created_time": "2026-01-02T08:00:00+08:00"
                if rid == "target"
                else "2026-01-02T00:10:00Z",
                "title": "试验材料分析" if rid == "target" else "材料",
            },
            {"content_vector": weaker if rid == "target" else nearest},
        )
        for rid, source, entities, start, end in cases
    ]
    assert (await parade.insert_many(collection, rows)).success_count == len(rows)
    repository = EventVectorRepository(parade)
    wanted = ["absent", entity]
    [plain] = await repository.search_by_entities(wanted, data_source_id="A")
    [vector] = await repository.search_similar_by_content(
        nearest, k=1, data_source_id="A", entity_ids=wanted
    )
    assert plain["id"] == vector["id"] == "target"
    assert vector["score"] == pytest.approx(0.5)
    start = datetime(2026, 1, 2)
    end = datetime(2026, 1, 2, 1, tzinfo=UTC)
    active = await repository.search_by_time_range(start, end, data_source_id="A")
    assert [item["id"] for item in active] == ["interval", "target"]

    assert not await parade.query(collection, VectorQuery(filters=Filter.any()))
    assert not await parade.query(
        collection, VectorQuery(vector=nearest, vector_field="content_vector", filters=Filter.any())
    )
    if parade.provider == "paradedb":
        visible = Filter.all(
            Filter.eq("data_source_id", "A"),
            Filter.one_of("entity_ids", wanted),
            Filter.range("start_time", gte=start, lte=end),
        )
        [bm25] = await parade.query(
            collection, VectorQuery(text="材料", text_fields=("title",), filters=visible, limit=1)
        )
        assert bm25.id == "target" and bm25.score > 0
        assert not await parade.query(
            collection, VectorQuery(text="材料", text_fields=("title",), filters=Filter.any())
        )


@pytest.mark.parametrize("parade", ["pgvector", "paradedb"], indirect=True)
async def test_patch_clears_old_generation_and_keeps_omitted_values(parade) -> None:
    collection = "source_chunks"
    vector = [1.0] + [0.0] * 2559
    original = VectorRecord(
        "chunk",
        {"source_id": "S", "generation_id": "g1", "references": ["old"], "content": "kept"},
        {"heading_vector": vector, "content_vector": vector},
    )
    patch = VectorRecord(
        "chunk",
        {"source_id": "T", "generation_id": None, "references": None, "heading_vector": None},
    )
    assert (await parade.upsert(collection, [original])).success_count == 1
    assert (await parade.upsert(collection, [patch])).success_count == 1
    stale = Filter.all(Filter.eq("source_id", "T"), Filter.eq("generation_id", "g1"))
    assert not await parade.query(collection, VectorQuery(filters=stale))
    visible = Filter.all(Filter.eq("source_id", "T"), Filter.eq("generation_id", None))
    [hit] = await parade.query(collection, VectorQuery(filters=visible, include_vectors=True))
    assert hit.payload["generation_id"] is None and hit.payload["references"] is None
    assert hit.payload["content"] == "kept"
    assert hit.vectors == {"content_vector": vector}
