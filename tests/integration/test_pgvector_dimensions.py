"""Exercise pgvector schema creation and HNSW limits on real PostgreSQL."""

import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from aimlab.sag.core.adapters.defaults import _backend_filter
from aimlab.sag.core.storage import pgvector_store
from aimlab.sag.core.storage.index_schemas import LITE_SOURCE_CHUNK_VECTOR_DIMENSIONS
from aimlab.sag.core.storage.repositories.search_scope import (
    ActiveGeneration,
    ActiveGenerationScope,
    active_generation_vector_filter,
)
from aimlab.sag.exceptions import StorageSchemaMismatchError

pytestmark = pytest.mark.integration


@pytest.fixture
async def pg_table(monkeypatch):
    port = os.getenv("SAG_UPGRADE_PG_PORT")
    if not port:
        pytest.skip("set SAG_UPGRADE_PG_PORT for the disposable sag_upgrade database")

    engine = create_async_engine(
        f"postgresql+asyncpg://sag_isolation:local-test-only@127.0.0.1:{int(port)}/sag_upgrade"
    )
    # Keep the wheel-upgrade fixture's published tables intact.
    table = f"test_{uuid4().hex}"
    monkeypatch.setattr(pgvector_store, "_table_ident", lambda index: table)
    try:
        yield engine, table
    finally:
        async with engine.begin() as conn:
            await conn.execute(text(f'DROP TABLE IF EXISTS "{table}"'))
        await engine.dispose()


async def test_pgvector_large_manifest_preserves_generation_pairs(pg_table) -> None:
    engine, _ = pg_table
    store = pgvector_store.PgVectorStore(runtime=SimpleNamespace(engine=lambda: engine))
    rows = [
        {"id": "current", "generation_id": "g0", "content_vector": [0.8, 0.6]},
        {"id": "wrong", "generation_id": "g1", "content_vector": [1.0, 0.0]},
    ]
    await store.bulk_index(
        "source_chunks", [dict(row, data_source_id="a", source_id="0") for row in rows]
    )
    active = tuple(ActiveGeneration("a", str(i), f"g{i}") for i in range(12_000))
    scope = ActiveGenerationScope(("a",), active, tuple(("a", g.source_id) for g in active))
    filters = _backend_filter(active_generation_vector_filter(scope), provider="pgvector")
    [hit] = await store.vector_search(
        index="source_chunks",
        field="content_vector",
        vector=[1.0, 0.0],
        size=1,
        filter_query=filters,
    )
    assert hit["id"] == "current"


async def test_pgvector_ranks_the_only_visible_generation_despite_hnsw_noise(pg_table) -> None:
    engine, table = pg_table
    store = pgvector_store.PgVectorStore(runtime=SimpleNamespace(engine=lambda: engine))
    await store.create_declared_table("source_chunks", 2)
    async with engine.begin() as conn:
        # Earlier pgvector releases default to a bounded, non-iterative HNSW scan.
        await conn.execute(text("SET hnsw.iterative_scan = off"))
        await conn.execute(
            text(
                f"""INSERT INTO "{table}"
                        (id, data_source_id, source_id, generation_id, content_vector)
                    SELECT 'noise-' || i, CASE WHEN i % 2 = 0 THEN 'b' ELSE 'a' END, 'doc',
                           CASE WHEN i % 2 = 0 THEN 'new' ELSE 'old' END,
                           ARRAY[1.0, i / 10000.0]::vector
                    FROM generate_series(1, 5000) i
                    UNION ALL SELECT 'current', 'a', 'doc', 'new', '[0,1]'::vector"""
            )
        )
        await conn.execute(text(f'ANALYZE "{table}"'))
    scope = ActiveGenerationScope(("a",), (ActiveGeneration("a", "doc", "new"),), (("a", "doc"),))
    filters = _backend_filter(active_generation_vector_filter(scope), provider="pgvector")
    hits = await store.vector_search(
        "source_chunks", "content_vector", [1.0, 0.0], size=1, filter_query=filters
    )
    assert [hit["id"] for hit in hits] == ["current"]


async def test_lite_metadata_only_chunk_reuses_declared_width_without_model_hint(pg_table) -> None:
    engine, _ = pg_table
    runtime = SimpleNamespace(engine=lambda: engine)
    store = pgvector_store.PgVectorStore(runtime=runtime, storage_mode="lite")
    await store.create_declared_table("source_chunks", LITE_SOURCE_CHUNK_VECTOR_DIMENSIONS)
    reopened = pgvector_store.PgVectorStore(runtime=runtime, storage_mode="lite")
    await reopened.index_document(
        "source_chunks",
        {"content": "metadata", "heading_vector": None, "content_vector": None},
        "chunk",
    )
    [row] = await reopened.get_documents("source_chunks", ["chunk"], include_vector=True)
    assert row["content"] == "metadata"
    assert row["heading_vector"] is None and row["content_vector"] is None


async def test_first_null_embedding_keeps_column_for_later_upserts(pg_table) -> None:
    engine, _ = pg_table
    store = pgvector_store.PgVectorStore(runtime=SimpleNamespace(engine=lambda: engine))
    index = "source_chunks"
    base = {"content_vector": [0.0, 1.0]}
    await store.bulk_index(
        index,
        [
            {"id": "empty", "content_vector": None, "heading_vector": None},
            {"id": "chunk", **base, "heading_vector": None},
        ],
    )
    [empty] = await store.get_documents(index, ["empty"], include_vector=True)
    assert empty["heading_vector"] is None and empty["content_vector"] is None
    [hit] = await store.vector_search(index, "content_vector", [1.0, 0.0], include_vector=True)
    assert hit["id"] == "chunk" and hit["_score"] == pytest.approx(0.5)
    assert hit["content_vector"] == base["content_vector"]
    assert not await store.search(index, {"terms": {"id": ["missing"]}})
    for patch, present in [
        ({"heading_vector": [1.0, 0.0]}, True),
        ({"content": "new text"}, True),
        ({"heading_vector": None}, False),
    ]:
        await store.index_document(index, patch, "chunk")
        [row] = await store.get_documents(index, ["chunk"], include_vector=True)
        assert (row["heading_vector"] is not None) == present
        assert row["content_vector"] is not None
    assert await store.vector_search(index, "heading_vector", [1.0, 0.0]) == []


async def test_pgvector_null_clear_checks_physical_width_even_after_inspection(pg_table) -> None:
    engine, _ = pg_table
    runtime = SimpleNamespace(engine=lambda: engine)
    index = "source_chunks"
    correct = pgvector_store.PgVectorStore(runtime=runtime, embedding_dimensions=16)
    wrong = pgvector_store.PgVectorStore(runtime=runtime, embedding_dimensions=4)
    row = {"heading_vector": [1.0] * 16}
    await correct.index_document(index, row, "keep")
    assert await wrong.validate_declared_table(index) == 16
    with pytest.raises(StorageSchemaMismatchError):
        await wrong.index_document(index, {"heading_vector": None}, "keep")
    [kept] = await correct.get_documents(index, ["keep"], include_vector=True)
    assert kept["heading_vector"] == row["heading_vector"]

    await correct.delete_index(index)
    await correct.index_document(index, row, "new")
    assert await correct.validate_declared_table(index) == 16


async def test_numeric_metadata_never_becomes_a_vector_column(pg_table) -> None:
    engine, _ = pg_table
    store = pgvector_store.PgVectorStore(runtime=SimpleNamespace(engine=lambda: engine))
    metadata = list(range(2**53, 2**53 + 10))
    document = {"references": metadata, "content_vector": [1.0, 2.0]}
    await store.index_document("source_chunks", document, "chunk")
    assert await store.validate_declared_table("source_chunks") == 2
    [row] = await store.get_documents("source_chunks", ["chunk"])
    assert row["references"] == metadata


@pytest.mark.parametrize("dimensions", [1, 8, 2000, 2001, 2560])
async def test_full_precision_pgvector_search(pg_table, dimensions: int) -> None:
    engine, table = pg_table
    runtime = SimpleNamespace(engine=lambda: engine)
    store = pgvector_store.PgVectorStore(runtime=runtime)
    index = "entity_vectors"
    await store.create_declared_table(index, dimensions)
    query = [0.0] * (dimensions - 1) + [1.0]
    await store.index_document(index, {"vector": query}, "match")
    other = [-1.0] if dimensions == 1 else list(reversed(query))
    await store.index_document(index, {"vector": other}, "other")

    reopened = pgvector_store.PgVectorStore(runtime=runtime)
    await reopened.validate_declared_table(index)
    with pytest.raises(StorageSchemaMismatchError):
        await reopened.validate_declared_table(index, dimensions + 1)
    hits = await reopened.vector_search(index, "vector", query)
    assert [hit["id"] for hit in hits] == ["match", "other"]
    assert [hit["_score"] for hit in hits] == pytest.approx([1.0, 0.0 if dimensions == 1 else 0.5])

    if dimensions == 2000:
        async with engine.begin() as conn:
            await conn.execute(text(f'DROP INDEX "{table}_vector_hnsw"'))
        with pytest.raises(StorageSchemaMismatchError):
            await reopened.validate_declared_table(index)
