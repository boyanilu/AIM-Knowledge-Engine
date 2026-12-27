"""冒烟测试:验证包可导入、公开 API 与版本可用。"""

import pytest

import aimlab.sag


def test_version_exposed() -> None:
    assert isinstance(aimlab.sag.__version__, str)
    assert aimlab.sag.__version__


def test_public_api_surface() -> None:
    # 顶层保持精简:入口、配置、生产状态合同、基类异常与版本。
    from aimlab.sag import (  # noqa: F401
        DataEngine,
        EngineCapabilities,
        EngineConfig,
        EngineEvent,
        EngineHealth,
        EngineObserver,
        EngineRuntime,
        MaintenancePolicy,
        MaintenanceResult,
        OperationEvent,
        OperationEventKind,
        SagError,
        SchemaStatus,
        SearchEvent,
        SearchOutcome,
        SearchStrategyMetric,
        available_strategies,
        document_configuration_digest,
    )

    assert set(aimlab.sag.__all__) == {
        "__version__",
        "available_strategies",
        "document_configuration_digest",
        "DataEngine",
        "EngineCapabilities",
        "EngineConfig",
        "EngineEvent",
        "EngineHealth",
        "EngineObserver",
        "EngineRuntime",
        "MaintenancePolicy",
        "MaintenanceResult",
        "OperationEvent",
        "OperationEventKind",
        "SagError",
        "SchemaStatus",
        "SearchEvent",
        "SearchOutcome",
        "SearchStrategyMetric",
    }


def test_engine_config_construct() -> None:
    from aimlab.sag import EngineConfig
    from aimlab.sag.config import (
        ElasticsearchVectorConfig,
        EmbeddingConfig,
        LLMConfig,
        RelationalConfig,
    )

    cfg = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(provider="mysql", user="sag2", password="x", database="sag2"),
        vector=ElasticsearchVectorConfig(hosts=["http://localhost:9200"]),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    assert cfg.language == "en"
    assert cfg.relational.port == 3306


def test_search_algorithm_registration_is_staged_before_engine_start() -> None:
    from aimlab.sag import DataEngine, EngineConfig, SagError
    from aimlab.sag.config import EmbeddingConfig, LLMConfig
    from aimlab.sag.modules.search import SearchExecutorSpec

    class HostExecutor:
        async def execute(self, request, plan):
            raise AssertionError("registration test does not execute searches")

    engine = DataEngine(
        EngineConfig(
            storage_mode="normal",
            llm=LLMConfig(api_key="k", model="m"),
            embedding=EmbeddingConfig(model="e"),
        )
    )
    engine.register_search_algorithm(
        SearchExecutorSpec(name="production", executor=HostExecutor(), version="host-1"),
        replace=True,
    )
    assert engine._pending_search_algorithms[0][0].version == "host-1"

    engine._started = True
    with pytest.raises(SagError, match="start.*之前") as caught:
        engine.register_search_algorithm(SearchExecutorSpec(name="late", executor=HostExecutor()))
    assert caught.value.code == "sag.state"
    assert caught.value.operation == "register_search_algorithm"
    assert caught.value.cause is None


def test_engine_config_zero_infra_default() -> None:
    """零基础设施:仅给 llm+embedding 即默认本地 SQLite + LanceDB,落盘 ./.zleap/。"""
    from pathlib import Path

    from aimlab.sag import EngineConfig
    from aimlab.sag.config import EmbeddingConfig, LLMConfig

    cfg = EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    assert cfg.vector is not None
    assert cfg.vector.provider == "lancedb"
    assert cfg.relational is not None
    assert cfg.relational.provider == "sqlite"
    assert Path(cfg.relational.path) == Path(".zleap") / "sag.db"
