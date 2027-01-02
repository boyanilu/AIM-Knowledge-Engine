"""Shared runtime tests on disposable SQLite and LanceDB stores with local models."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from aimlab.sag import DataEngine, EngineConfig, EngineRuntime
from aimlab.sag.config import (
    EmbeddingConfig,
    InfinityVectorConfig,
    LLMConfig,
    MilvusVectorConfig,
    ParadeDBVectorConfig,
    PostgresConnectionConfig,
    RerankConfig,
    RuntimeLimits,
)
from aimlab.sag.core.adapters import AdapterRegistry, defaults, registry
from aimlab.sag.exceptions import ConfigError, StateError, ValidationError
from aimlab.sag.runtime import RuntimeResource

# Schema creation touches real SQLite and LanceDB files on Windows runners.
_STORAGE_TIMEOUT = 30


def _config(path):
    return EngineConfig(
        data_dir=str(path),
        storage_mode="normal",
        llm=LLMConfig(model="local", api_key="offline"),
        embedding=EmbeddingConfig(model="local", schema_dimensions=16),
        runtime_limits=RuntimeLimits(embedding_concurrency=2),
    )


def test_remote_runtime_scope_includes_namespace_generation_and_credentials(tmp_path):
    from aimlab.sag.config import QdrantVectorConfig
    from aimlab.sag.storage import vector_generation_name

    vector = QdrantVectorConfig(url="https://remote.example", api_key="test-key")
    config = _config(tmp_path).model_copy(update={"vector": vector})
    runtime = EngineRuntime(config)
    assert runtime.matches(config)
    assert runtime.matches(config.model_copy(update={"language": "zh"}))
    for changed in (
        {"namespace": "second"},
        {"generation": vector_generation_name("1" * 32)},
        {"url": "https://other.example"},
        {"api_key": "other-key"},
    ):
        assert not runtime.matches(
            config.model_copy(update={"vector": vector.model_copy(update=changed)})
        )


@pytest.mark.parametrize(
    "vector",
    [
        ParadeDBVectorConfig(
            connection=PostgresConnectionConfig(user="test", password="", database="vectors")
        ),
        MilvusVectorConfig(url="https://vector.example"),
        InfinityVectorConfig(url="https://vector.example"),
    ],
    ids=["paradedb", "milvus", "infinity"],
)
async def test_fixed_index_language_allows_per_source_prompt_overrides(
    tmp_path, monkeypatch, vector
):
    config = _config(tmp_path).model_copy(update={"vector": vector})
    with pytest.raises(ValidationError):
        type(vector).model_validate({**vector.model_dump(), "index_language": "unknown"})
    with pytest.raises(ConfigError, match="language"):
        EngineRuntime(config).bind(language="zh")

    fixed = vector.model_copy(update={"index_language": "zh"})
    pinned = config.model_copy(update={"vector": fixed})
    runtime = EngineRuntime(pinned)
    assert runtime.matches(pinned.model_copy(update={"language": "zh"}))
    assert not runtime.matches(config)
    assert not runtime.matches(
        config.model_copy(update={"vector": vector.model_copy(update={"index_language": "en"})})
    )
    monkeypatch.setattr(runtime, "_initialize_schema", AsyncMock())
    async with (
        runtime.bind("one", language="en", health_check=False) as english,
        runtime.bind("two", language="zh", health_check=False) as chinese,
    ):
        assert english.resources.vector is chinese.resources.vector
        assert english.resources.prompts.language == "en"
        assert chinese.resources.prompts.language == "zh"

    # Direct factories, including the one used for retirement, honor the pinned
    # analyzer even if the caller supplies a different prompt language.
    monkeypatch.setattr("httpx.Client", Mock())
    adapter = AdapterRegistry().create_vector_store(vector.provider, config=fixed, language="en")
    try:
        backend = adapter._raw()
        assert (backend._language if vector.provider == "paradedb" else backend.language) == "zh"
    finally:
        await adapter.close()


async def test_binding_shares_limits_and_pools_but_keeps_prompts_and_source_state_local(tmp_path):
    config = _config(tmp_path)
    config.rerank = RerankConfig(model="local", base_url="http://127.0.0.1:1")
    runtime = EngineRuntime(config)
    one, two = (
        runtime.bind("one", language="zh", health_check=False),
        runtime.bind("two", language="en", health_check=False),
    )
    await asyncio.gather(one.start(), one.start(), two.start())
    try:
        assert (one.data_source_id, two.data_source_id) == ("one", "two")
        assert one.resources.relational.engine() is two.resources.relational.engine()
        assert one.resources.vector is two.resources.vector
        assert one.resources.embedding is two.resources.embedding
        assert one.resources.llm is two.resources.llm
        assert one.resources.prompts.language == "zh"
        assert two.resources.prompts.language == "en"
        assert one.resources.rerank is not two.resources.rerank
        assert one._operations() is not two._operations()

        # Count actual in-flight calls below the limiter, not just limiter configuration.
        active = peak = 0
        gate = asyncio.Event()
        ready = asyncio.Event()

        async def embed(text):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == 2:
                ready.set()
            try:
                await gate.wait()
                return [1.0] * 16
            finally:
                active -= 1

        one.resources.embedding.inner.generate = embed
        calls = asyncio.gather(
            *(
                handle.resources.embedding.generate("local")
                for _ in range(3)
                for handle in (one, two)
            )
        )
        try:
            await asyncio.wait_for(ready.wait(), timeout=5)
            assert one.runtime_snapshot[RuntimeResource.EMBEDDING].waiting == 4
        finally:
            gate.set()
            await calls
        assert peak == 2
        assert two.runtime_snapshot[RuntimeResource.EMBEDDING].peak_active == 2
        close = AsyncMock(wraps=two.resources.embedding.close)
        two.resources.embedding.close = close
        await asyncio.gather(one.aclose(), one.aclose())
        close.assert_not_awaited()
        assert await two.resources.embedding.generate("local") == [1.0] * 16
        drain = asyncio.create_task(runtime.aclose())
        await asyncio.sleep(0)
        assert not drain.done()
        with pytest.raises(StateError):
            runtime.bind("late")
        await two.aclose()
        await asyncio.wait_for(drain, timeout=5)
        close.assert_awaited_once()
    finally:
        await asyncio.gather(one.aclose(), two.aclose())
        await runtime.aclose()


async def test_runtime_awaits_aclose_only_model_once_after_last_handle(tmp_path):
    model = SimpleNamespace(generate=AsyncMock(), batch_generate=AsyncMock(), aclose=AsyncMock())
    adapters = AdapterRegistry()
    adapters.register("embedding", "openai", lambda **_: model)
    runtime = EngineRuntime(_config(tmp_path), adapters=adapters)
    try:
        async with runtime.bind("one", health_check=False):
            async with runtime.bind("two", health_check=False):
                model.aclose.assert_not_called()
            model.aclose.assert_not_called()
    finally:
        await asyncio.gather(runtime.aclose(), runtime.aclose())
    model.aclose.assert_awaited_once_with()


async def test_private_registry_does_not_follow_global_replacements_or_another_owner(
    tmp_path, monkeypatch
):
    class First(defaults.OpenAIEmbeddingAdapter):
        pass

    class Second(defaults.OpenAIEmbeddingAdapter):
        pass

    configs = _config(tmp_path)
    adapters = AdapterRegistry()
    adapters.register("embedding", "openai", First)
    first = EngineRuntime(configs, adapters=adapters)
    adapters.register("embedding", "openai", Second)
    second = EngineRuntime(configs, adapters=adapters)
    monkeypatch.setitem(registry._PROVIDERS["embedding"], "openai", Second)

    async with first.bind("a") as a, second.bind("b") as b, DataEngine(configs, "c") as c:
        assert type(a.resources.embedding.inner) is First
        assert type(b.resources.embedding.inner) is Second
        assert type(c.resources.embedding.inner) is Second
        assert a.resources.vector is not b.resources.vector
        assert (
            type(EngineRuntime(configs)._adapters.create_embedding())
            is defaults.OpenAIEmbeddingAdapter
        )
        assert first.matches(configs.model_copy(update={"language": "zh"}))
        assert not first.matches(_config(tmp_path / "other"))
        configs.llm.api_key = "changed"
        assert not first.matches(configs)
        assert a._config.llm.api_key == "offline"
    await first.aclose()
    await second.aclose()


async def test_cancelled_start_does_not_release_a_different_handle(tmp_path, monkeypatch):
    runtime = EngineRuntime(_config(tmp_path))
    bound = runtime.bind("b")
    await bound.init_schema()
    started = asyncio.Event()
    async with runtime.bind("a") as good:

        async def pending(*args):
            started.set()
            await asyncio.Future()

        monkeypatch.setattr(good.resources.relational, "ping", pending)
        startup = asyncio.create_task(bound.start())
        try:
            await asyncio.wait_for(started.wait(), timeout=_STORAGE_TIMEOUT)
        finally:
            startup.cancel()
            await asyncio.gather(startup, return_exceptions=True)
        with pytest.raises(asyncio.CancelledError):
            await startup
        assert await good.source_state("missing") is None
        with pytest.raises(StateError):
            _ = bound.resources
    await asyncio.wait_for(runtime.aclose(), timeout=5)
    with pytest.raises(StateError):
        await bound.start()


async def _cancel_during_cleanup(task, entered, resume, attempts=1):
    try:
        await asyncio.wait_for(entered.wait(), timeout=_STORAGE_TIMEOUT)
        for _ in range(attempts):
            task.cancel()
            await asyncio.sleep(0)
    finally:
        # Cleanup is shielded from cancellation. Leaving this gate closed on
        # timeout would strand the task and hang event-loop teardown.
        resume.set()
        if not entered.is_set():
            task.cancel()
        await asyncio.wait_for(
            asyncio.gather(task, return_exceptions=True), timeout=_STORAGE_TIMEOUT
        )
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize("shared, attempts", [(True, 1), (True, 2), (False, 2)])
async def test_cancelled_close_finishes_client_shutdown(tmp_path, monkeypatch, shared, attempts):
    config = _config(tmp_path)
    runtime = EngineRuntime(config) if shared else None
    handle = (
        runtime.bind("source", health_check=False)
        if runtime
        else DataEngine(config, "source", health_check=False)
    )
    await handle.start()
    entered = asyncio.Event()
    resume = asyncio.Event()
    closed = asyncio.Event()
    original = handle.resources.embedding.close

    async def delayed_close():
        entered.set()
        await resume.wait()
        await original()
        closed.set()

    monkeypatch.setattr(handle.resources.embedding, "close", delayed_close)
    closing = asyncio.create_task(handle.aclose())
    await _cancel_during_cleanup(closing, entered, resume, attempts)
    if runtime:
        await asyncio.wait_for(runtime.aclose(), timeout=5)
    assert closed.is_set()
    with pytest.raises(StateError):
        _ = handle.resources


async def test_cancel_during_schema_cleanup_detaches_the_released_container(tmp_path, monkeypatch):
    runtime = EngineRuntime(_config(tmp_path))
    handle = runtime.bind("source", health_check=False)
    entered, resume = asyncio.Event(), asyncio.Event()
    release = runtime._release

    async def delayed_release():
        entered.set()
        await resume.wait()
        await release()

    monkeypatch.setattr(runtime, "_release", delayed_release)
    initializing = asyncio.create_task(handle.init_schema())
    await _cancel_during_cleanup(initializing, entered, resume)
    await asyncio.wait_for(runtime.aclose(), timeout=5)
    with pytest.raises(StateError):
        _ = handle.resources


async def test_config_integrity_and_unbound_search_engine(tmp_path):
    config = _config(tmp_path)
    runtime = EngineRuntime(config)
    pending = runtime.bind("pending")
    pending._config.embedding.model = "unrelated"
    with pytest.raises(ConfigError):
        await pending.start()
    async with runtime.bind() as reader:
        assert reader.data_source_id is None
    await runtime.aclose()


async def test_only_explicit_provisioning_adds_missing_sources_and_preserves_existing_metadata(
    tmp_path,
):
    from sqlalchemy import select

    from aimlab.sag.db import DataSource

    runtime = EngineRuntime(_config(tmp_path))
    bound = runtime.bind("source", health_check=False)
    await bound.start()
    try:
        async with bound.resources.relational.session_factory()() as session:
            assert await session.get(DataSource, "source") is None
        assert await bound.ensure_data_source("First", "description") == "source"
        assert await bound.ensure_data_source("Other") == "source"
        async with bound.resources.relational.session_factory()() as session:
            row = await session.scalar(select(DataSource).where(DataSource.id == "source"))
            assert (row.name, row.description) == ("First", "description")
    finally:
        await bound.aclose()
    await asyncio.wait_for(runtime.aclose(), timeout=5)


async def test_data_source_provisioning_retries_sqlite_lock(tmp_path, monkeypatch):
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.ext.asyncio import AsyncSession

    from aimlab.sag.db import DataSource

    async with DataEngine(_config(tmp_path), "source", health_check=False) as engine:
        original = AsyncSession.commit
        attempts = 0

        async def commit(session):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise OperationalError("INSERT", {}, Exception("database is locked"))
            await original(session)

        monkeypatch.setattr(AsyncSession, "commit", commit)
        await engine.ensure_data_source("First")
        assert attempts == 3
        async with engine.resources.relational.session_factory()() as session:
            assert await session.get(DataSource, "source") is not None
