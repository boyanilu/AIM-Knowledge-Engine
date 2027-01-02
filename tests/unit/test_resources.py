"""实例级 ResourceContainer 单测(免真机)。"""

from __future__ import annotations

import pytest

from aimlab.sag.core import resources
from aimlab.sag.core.adapters import defaults
from aimlab.sag.exceptions import ErrorCode, SagError


def _local_config():
    from aimlab.sag import EngineConfig
    from aimlab.sag.config import EmbeddingConfig, LLMConfig

    return EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="test", model="test-llm"),
        embedding=EmbeddingConfig(model="test-embedding"),
    )


def test_build_container_default_stack() -> None:
    c = resources.build_container(_local_config())
    assert isinstance(c, resources.ResourceContainer)
    assert isinstance(c.vector, defaults.LanceDBVectorStore)
    assert isinstance(c.relational, defaults.SqlAlchemyRelationalStore)
    assert c.relational.provider == "sqlite"  # 默认零基础设施本地栈
    assert c.rerank is None  # 未配置 rerank 时不创建适配器


@pytest.mark.parametrize(
    "provider",
    ["pgvector", "oceanbase", "es", "lancedb", "paradedb", "milvus", "qdrant", "infinity"],
)
def test_storage_uses_schema_dimensions_not_request_dimensions(monkeypatch, provider):
    from types import SimpleNamespace

    from aimlab.sag.config import EmbeddingConfig

    captured = {}

    def create_vector_store(name, **kwargs):
        captured.update(provider=name, **kwargs)
        return object()

    monkeypatch.setattr(resources.registry, "create_vector_store", create_vector_store)
    monkeypatch.setattr(resources.registry, "create_relational_store", lambda *a, **kw: object())
    resources.build_storage(
        SimpleNamespace(
            storage_mode="normal",
            vector=SimpleNamespace(provider=provider),
            relational=SimpleNamespace(provider="sqlite"),
            language="zh",
            embedding=EmbeddingConfig(
                model="fixed", schema_dimensions=1024, request_dimensions=None
            ),
        )
    )
    assert captured["provider"] == provider
    assert captured["embedding_dimensions"] == 1024
    if provider in {"paradedb", "milvus", "infinity"}:
        assert captured["language"] == "zh"
    else:
        assert "language" not in captured


@pytest.mark.parametrize("provider", ["milvus", "qdrant", "infinity"])
async def test_remote_vector_registration_can_be_inspected_offline(provider):
    from aimlab.sag.core.adapters import AdapterRegistry, Capability, VectorStore

    registry = AdapterRegistry()
    assert provider in registry.available_providers("vector")
    assert {
        Capability.VECTOR_KNN,
        Capability.FILTERED_KNN,
        Capability.LEXICAL_SEARCH,
    } <= registry.capabilities("vector", provider)
    adapter = registry.create_vector_store(provider)
    assert isinstance(adapter, VectorStore)
    assert adapter.provider == provider
    await adapter.close()


def test_build_container_creates_rerank_adapter_when_configured() -> None:
    from aimlab.sag.config import EmbeddingConfig, EngineConfig, LLMConfig, RerankConfig

    cfg = EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
        rerank=RerankConfig(model="r", base_url="https://rerank.test"),
    )
    c = resources.build_container(cfg)
    assert c.rerank is not None


def test_two_containers_are_isolated() -> None:
    config = _local_config()
    a = resources.build_container(config)
    b = resources.build_container(config)
    assert a is not b
    assert a.relational is not b.relational
    assert a.vector is not b.vector


def test_postgres_runtime_passes_independent_connect_and_command_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aimlab.sag.config import RelationalConfig
    from aimlab.sag.core.storage import runtime

    captured: dict[str, object] = {}
    sentinel = object()

    def create_engine(url: str, **kwargs: object) -> object:
        captured["url"] = url
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(runtime, "create_async_engine", create_engine)
    sql = runtime.SqlRuntime(
        RelationalConfig(
            provider="postgres",
            user="runtime",
            password="secret",
            database="sag",
            connect_timeout=7,
            command_timeout=19,
        )
    )

    assert sql.engine() is sentinel
    assert captured["connect_args"] == {
        "server_settings": {"timezone": "UTC"},
        "timeout": 7.0,
        "command_timeout": 19.0,
    }


async def test_storage_resources_close_each_store_once() -> None:
    calls: list[str] = []

    class Store:
        def __init__(self, name: str) -> None:
            self.name = name

        async def close(self) -> None:
            calls.append(self.name)

    storage = resources.StorageResources(
        relational=Store("relational"),  # type: ignore[arg-type]
        vector=Store("vector"),  # type: ignore[arg-type]
    )
    await storage.aclose()
    assert calls == ["vector", "relational"]


async def test_relational_store_closes_even_when_vector_close_fails() -> None:
    calls: list[str] = []

    class Vector:
        async def close(self) -> None:
            calls.append("vector")
            raise RuntimeError("vector close failed")

    class Relational:
        async def close(self) -> None:
            calls.append("relational")

    storage = resources.StorageResources(
        relational=Relational(),  # type: ignore[arg-type]
        vector=Vector(),  # type: ignore[arg-type]
    )
    with pytest.raises(SagError, match="vector close failed") as caught:
        await storage.aclose()
    assert caught.value.operation == "aclose"
    assert isinstance(caught.value.cause, RuntimeError)
    assert calls == ["vector", "relational"]


async def test_engine_clears_lifecycle_state_when_close_fails() -> None:
    from aimlab.sag import DataEngine

    class FailingResources:
        async def aclose(self) -> None:
            raise RuntimeError("close failed")

    engine = DataEngine.__new__(DataEngine)
    engine._started = True
    engine._resources = FailingResources()
    engine._session_factory = engine._repositories = object()
    engine._loader = engine._extractor = object()

    with pytest.raises(SagError, match="close failed") as caught:
        await engine.aclose()

    assert caught.value.code == ErrorCode.UNEXPECTED
    assert caught.value.operation == "aclose"
    assert isinstance(caught.value.cause, RuntimeError)

    assert engine._started is False
    assert engine._resources is None
    assert engine._session_factory is None
    assert engine._repositories is None


def test_engine_resources_property_requires_start() -> None:
    from aimlab.sag import DataEngine, EngineConfig
    from aimlab.sag.config import EmbeddingConfig, LLMConfig, RelationalConfig

    cfg = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(provider="mysql", user="u", password="p", database="d"),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    engine = DataEngine(cfg)
    with pytest.raises(SagError) as caught:
        _ = engine.resources

    assert caught.value.code == ErrorCode.STATE
    assert caught.value.operation == "resources"
    assert caught.value.cause is None


def test_relational_config_accepts_oceanbase() -> None:
    from aimlab.sag.config import RelationalConfig

    assert RelationalConfig(provider="oceanbase", port=2881).provider == "oceanbase"


def test_provider_helper_ignores_ai_client_provider() -> None:
    """AI 侧 provider(openai/litellm)属客户端实现,不应被当作适配器 provider。"""
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        llm=SimpleNamespace(provider="litellm"),
        vector=SimpleNamespace(provider="pgvector"),
    )
    assert resources._provider(cfg, "llm") is None  # AI 侧永远用默认适配器
    assert resources._provider(cfg, "embedding") is None
    assert resources._provider(cfg, "vector") == "pgvector"  # 兼容 vector.provider 对象形式


def test_provider_helper_reads_engine_config_vector_provider() -> None:
    """EngineConfig 的强类型 vector 配置必须被容器读取。"""
    from aimlab.sag.config import (
        EmbeddingConfig,
        EngineConfig,
        LLMConfig,
        PgVectorConfig,
        PostgresConnectionConfig,
        RelationalConfig,
    )

    cfg = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(provider="postgres", user="u", password="p", database="d"),
        vector=PgVectorConfig(
            connection=PostgresConnectionConfig(user="u", password="p", database="v")
        ),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    assert resources._provider(cfg, "vector") == "pgvector"
    assert resources._provider(cfg, "relational") == "postgres"


def test_build_container_respects_vector_provider() -> None:
    """build_container 按强类型 vector 配置构建对应适配器。"""
    from aimlab.sag.config import (
        EmbeddingConfig,
        EngineConfig,
        LLMConfig,
        PgVectorConfig,
        PostgresConnectionConfig,
        RelationalConfig,
    )

    cfg = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(provider="postgres"),
        vector=PgVectorConfig(
            connection=PostgresConnectionConfig(user="u", password="p", database="v")
        ),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    c = resources.build_container(cfg)
    assert isinstance(c.vector, defaults.PgVectorStoreAdapter)
    assert c.relational.provider == "postgres"


async def test_relational_ping_wraps_errors_as_storage_error() -> None:
    """ping 失败应包装为 StorageError,带清晰后端提示。"""
    from aimlab.sag.exceptions import StorageError

    store = defaults.SqlAlchemyRelationalStore("mysql")

    def _boom() -> object:
        raise RuntimeError("no db")

    store.session_factory = _boom  # type: ignore[method-assign]
    with pytest.raises(StorageError):
        await store.ping(timeout=1.0)
