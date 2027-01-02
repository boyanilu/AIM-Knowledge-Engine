"""Optional contract checks against disposable loopback services, with no model calls.

Set PYTHON_DOTENV_DISABLED=1 and SAG_TEST_<PROVIDER>_PORT for each service to run.
ParadeDB also requires SAG_TEST_PARADEDB_{DATABASE,USER,PASSWORD}. Use a dedicated
database ending in _test or _smoke with vector and pg_search already installed.
Its user only needs to create schemas inside that database.
"""

from __future__ import annotations

import os
import re
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pytest
from sqlalchemy import event

from aimlab.sag.config import EmbeddingConfig, EngineConfig, LLMConfig
from aimlab.sag.core.adapters import VectorStore
from aimlab.sag.exceptions import ValidationError
from aimlab.sag.storage import (
    Filter,
    InfinityVectorConfig,
    MilvusVectorConfig,
    ParadeDBVectorConfig,
    PostgresConnectionConfig,
    QdrantVectorConfig,
    RelationalConfig,
    RemoteVectorConfig,
    SqlRuntime,
    VectorQuery,
    VectorRecord,
    VectorTableResult,
    build_storage,
    discard_vector_generation,
    prepare_vector_generation,
    vector_generation_name,
)

pytestmark = pytest.mark.integration

_REMOTE = {
    "qdrant": QdrantVectorConfig,
    "milvus": MilvusVectorConfig,
    "infinity": InfinityVectorConfig,
}
_TABLE = "source_chunks"
_WIDTH = 2560


def _provider_case(provider: str):
    key = f"SAG_TEST_{provider.upper()}_PORT"
    disabled = os.getenv("PYTHON_DOTENV_DISABLED") != "1" or not os.getenv(key)
    reason = f"Set PYTHON_DOTENV_DISABLED=1 and {key} for a disposable service"
    return pytest.param(provider, marks=pytest.mark.skipif(disabled, reason=reason))


def _config(provider: str, namespace: str, root: Path) -> EngineConfig:
    prefix = f"SAG_TEST_{provider.upper()}_"
    port = int(os.environ[prefix + "PORT"])
    if not 1 <= port <= 65535:
        pytest.fail(f"Invalid {prefix}PORT")
    if provider == "paradedb":
        for field in ("USER", "PASSWORD", "DATABASE"):
            if not os.getenv(prefix + field):
                pytest.fail(f"Missing {prefix}{field}")
        database = os.environ[prefix + "DATABASE"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*_(test|smoke)", database):
            pytest.fail("ParadeDB requires a dedicated database ending in _test or _smoke")
        vector = ParadeDBVectorConfig(
            connection=PostgresConnectionConfig(
                host="127.0.0.1",
                port=port,
                database=database,
                user=os.environ[prefix + "USER"],
                password=os.environ[prefix + "PASSWORD"],
            )
        )
    else:
        vector = _REMOTE[provider](url=f"http://127.0.0.1:{port}", namespace=namespace)
    return EngineConfig(
        data_dir=str(root),
        storage_mode="normal",
        relational=RelationalConfig(provider="sqlite", path=":memory:"),
        vector=vector,
        language="zh",
        llm=LLMConfig(model="offline", api_key="offline"),
        embedding=EmbeddingConfig(model="offline", schema_dimensions=_WIDTH),
    )


@asynccontextmanager
async def _store(config: EngineConfig, namespace: str) -> AsyncIterator[VectorStore]:
    async with aclosing(build_storage(config)) as resources:
        if isinstance(config.vector, ParadeDBVectorConfig):
            # Set this pool's search path on every connection. Extensions live in public.
            runtime = getattr(resources.vector, "runtime", None)
            assert isinstance(runtime, SqlRuntime)
            engine = runtime.engine()

            @event.listens_for(engine.sync_engine, "do_connect")
            def set_schema(dialect, record, args, params):
                params.setdefault("server_settings", {})["search_path"] = f"{namespace}, public"

            async with engine.connect() as conn:
                schema = await conn.exec_driver_sql("SELECT current_schema()")
                assert schema.scalar_one() == namespace
        yield resources.vector


@asynccontextmanager
async def _generation(base: EngineConfig, namespace: str) -> AsyncIterator[EngineConfig]:
    # A restricted PostgreSQL account cannot create and drop entire databases.
    if isinstance(base.vector, ParadeDBVectorConfig):
        runtime = SqlRuntime(base.vector.connection)
        try:
            async with runtime.engine().begin() as conn:
                await conn.exec_driver_sql(f'CREATE SCHEMA "{namespace}"')
            try:
                yield base
            finally:
                async with runtime.engine().begin() as conn:
                    await conn.exec_driver_sql(f'DROP SCHEMA "{namespace}" CASCADE')
                    result = await conn.exec_driver_sql(f"SELECT to_regnamespace('{namespace}')")
                    assert result.scalar_one() is None
        finally:
            await runtime.close()
        return

    assert isinstance(base.vector, RemoteVectorConfig)
    generation = uuid4().hex
    vector = base.vector.model_copy(update={"generation": vector_generation_name(generation)})
    target = base.model_copy(update={"vector": vector})
    await prepare_vector_generation(base, target)
    async with _store(target, namespace) as store:
        assert not await store.schema_object_names()
    try:
        yield target
        with pytest.raises(ValidationError):
            await discard_vector_generation(base, generation, active_generation=generation)
        async with _store(target, namespace) as store:
            assert await store.schema_object_names() == {_TABLE}
    finally:
        await discard_vector_generation(base, generation, active_generation=None)
    async with _store(target, namespace) as store:
        assert not await store.schema_object_names()


def _vector(x: float, y: float) -> list[float]:
    # Keep integer coordinates alongside floating-point zeros to exercise JSON coercion.
    return [x, y] + [0.0] * (_WIDTH - 2)


def _chunk(key: str, source: str, generation: str, owner: str = "a") -> VectorRecord:
    return VectorRecord(
        id=key,
        payload={
            "chunk_id": key,
            "source_id": source,
            "generation_id": generation,
            "data_source_id": owner,
            "heading": "轴承润滑",
            "content": "轴承润滑",
        },
        vectors={"content_vector": _vector(1, 0), "heading_vector": _vector(0, 1)},
    )


async def _check_arrow(store: VectorStore, ids: list[str]) -> None:
    fields = ("heading_vector", "content_vector")
    rows = []
    async for batch in store.read_vector_batches(_TABLE, fields, ids=ids, batch_size=2):
        assert isinstance(batch, pa.RecordBatch)
        assert 1 <= batch.num_rows <= 2
        for field in fields:
            assert batch.column(field).type == pa.list_(pa.float32(), _WIDTH)
        rows.extend(batch.to_pylist())
    assert sorted(row["id"] for row in rows) == sorted(ids)
    by_id = {row["id"]: row for row in rows}
    assert by_id["current"]["heading_vector"] is None
    assert by_id["current"]["content_vector"] == pytest.approx(_vector(0.6, 0.8))
    assert by_id["foreign"]["data_source_id"] == "b"
    assert by_id["secondary"]["heading_vector"] == pytest.approx(_vector(0, 1))
    required = [
        row["id"]
        async for batch in store.read_vector_batches(
            _TABLE, fields, ids=ids, batch_size=2, required_fields=("heading_vector",)
        )
        for row in batch.to_pylist()
    ]
    assert sorted(required) == sorted(set(ids) - {"current"})


async def _check_search(store: VectorStore) -> None:
    # The three stronger hits violate either the owner or a source/generation pair.
    scope = Filter.all(
        Filter.eq("data_source_id", "a"),
        Filter.any(
            Filter.all(Filter.eq("source_id", "alpha"), Filter.eq("generation_id", "one")),
            Filter.all(Filter.eq("source_id", "beta"), Filter.eq("generation_id", "two")),
        ),
    )
    dense = VectorQuery(vector=_vector(1, 0), vector_field="content_vector", filters=scope, limit=1)
    hits = await store.query(_TABLE, dense)
    assert [hit.id for hit in hits] == ["current"]
    assert hits[0].score == pytest.approx(0.8, abs=1e-5)  # (1 + cosine) / 2
    text = VectorQuery(
        text="轴承润滑", text_fields=("heading^2", "content"), filters=scope, limit=1
    )
    hits = await store.query(_TABLE, text)
    assert [hit.id for hit in hits] == ["current"]
    assert hits[0].score > 0
    visible = await store.query(_TABLE, VectorQuery(filters=scope))
    assert sorted(hit.id for hit in visible) == ["current", "secondary"]


async def _check_deletion(store: VectorStore, ids: list[str]) -> None:
    for _ in range(2):
        deleted = await store.delete(_TABLE, ["stale"])
        assert deleted.succeeded_ids == ("stale",)
        assert not deleted.failed_items
        await store.publish([_TABLE])
        assert not await store.get_many(_TABLE, ["stale"])

    progress = []

    async def on_progress(plan: tuple[str, ...], result: VectorTableResult | None) -> None:
        progress.append((plan, result))

    plan = ("entities", "events", "associations", "chunks")
    receipts = await store.delete_partition("a", on_progress=on_progress)
    assert len(receipts) == len(plan)
    assert progress == [(plan, result) for result in (None, *receipts)]
    assert receipts[:3] == tuple(VectorTableResult(i, None, None) for i in range(3))
    assert receipts[3].position == 3 and receipts[3].deleted_rows == 3
    assert receipts[3].elapsed_ms is not None
    assert (await store.delete_partition("a"))[3].deleted_rows == 0
    await store.publish([_TABLE])
    assert [row.id for row in await store.get_many(_TABLE, ids)] == ["foreign"]


@pytest.mark.parametrize("provider", [_provider_case(p) for p in ("paradedb", *_REMOTE)])
async def test_search_backend(provider: str, tmp_path: Path) -> None:
    namespace = f"devtest{uuid4().hex[:12]}"
    base = _config(provider, namespace, tmp_path)
    current = _chunk("current", "alpha", "one")
    current.payload["heading"] = ""
    current.vectors.pop("heading_vector")
    current.vectors["content_vector"] = _vector(0.6, 0.8)
    secondary = _chunk("secondary", "beta", "two")
    rows = [
        current,
        secondary,
        _chunk("stale", "alpha", "two"),
        _chunk("crossed", "beta", "one"),
        _chunk("foreign", "alpha", "one", "b"),
    ]
    ids = [row.id for row in rows]
    async with _generation(base, namespace) as config:
        async with _store(config, namespace) as store:
            assert store.provider == provider
            await store.ping(timeout=10)
            assert not await store.schema_object_names()
            await store.create_schema_object(_TABLE, _WIDTH)
            inserted = await store.insert_many(_TABLE, rows)
            assert not inserted.failed_items
            assert sorted(inserted.succeeded_ids) == sorted(ids)
            await store.publish([_TABLE])

            duplicate = _chunk("current", "alpha", "one")
            duplicate.payload["content"] = "不应覆盖"
            rejected = await store.insert_many(_TABLE, [duplicate])
            assert not rejected.succeeded_ids
            assert [item.id for item in rejected.failed_items] == ["current"]
            secondary.payload.update(heading="液压系统", content="液压系统")
            secondary.vectors["content_vector"] = _vector(0, 1)
            assert (await store.upsert(_TABLE, [secondary])).succeeded_ids == ("secondary",)
            await store.publish([_TABLE])

        async with _store(config, namespace) as store:
            assert await store.schema_object_names() == {_TABLE}
            assert await store.validate_schema_object(_TABLE, _WIDTH) == _WIDTH
            saved = {row.id: row.payload for row in await store.get_many(_TABLE, ids)}
            assert saved["current"]["content"] == "轴承润滑"
            assert saved["secondary"]["content"] == "液压系统"
            await _check_arrow(store, ids)
            await _check_search(store)
            await _check_deletion(store, ids)
