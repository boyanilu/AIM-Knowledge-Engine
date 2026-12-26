"""Exercise both sides of pgvector's full-precision HNSW limit on real PostgreSQL."""

import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from aimlab.sag.core.storage import pgvector_store
from aimlab.sag.exceptions import StorageSchemaMismatchError


@pytest.mark.integration
@pytest.mark.parametrize("dimensions", [1, 8, 2000, 2001, 2560])
async def test_full_precision_pgvector_search(monkeypatch, dimensions: int) -> None:
    port = os.getenv("SAG_UPGRADE_PG_PORT")
    if not port:
        pytest.skip("set SAG_UPGRADE_PG_PORT for the disposable sag_upgrade database")

    engine = create_async_engine(
        f"postgresql+asyncpg://sag_isolation:local-test-only@127.0.0.1:{int(port)}/sag_upgrade"
    )
    # Keep the wheel-upgrade fixture's published tables intact.
    table = f"test_{uuid4().hex}"
    monkeypatch.setattr(pgvector_store, "_table_ident", lambda index: table)
    runtime = SimpleNamespace(engine=lambda: engine)
    store = pgvector_store.PgVectorStore(runtime=runtime)
    index = "entity_vectors"
    try:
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
        assert [hit["_score"] for hit in hits] == pytest.approx(
            [1.0, 0.0 if dimensions == 1 else 0.5]
        )

        if dimensions == 2000:
            async with engine.begin() as conn:
                await conn.execute(text(f'DROP INDEX "{table}_vector_hnsw"'))
            with pytest.raises(StorageSchemaMismatchError):
                await reopened.validate_declared_table(index)
    finally:
        async with engine.begin() as conn:
            await conn.execute(text(f'DROP TABLE IF EXISTS "{table}"'))
        await engine.dispose()
