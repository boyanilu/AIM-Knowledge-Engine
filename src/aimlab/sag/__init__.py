"""aimlab-sag —— SAG 数据引擎(写入 / 抽取 / 检索 / 查询)。

主入口::

    from aimlab.sag import DataEngine, EngineConfig

细节按需从子模块导入(遵循主流库惯例,保持顶层精简):

- 存储配置/资源 → ``aimlab.sag.storage`` (VectorConfig / StorageResources / build_storage)
- 其他配置子模型 → ``aimlab.sag.config``
  (LLMConfig / VLMConfig / ImageProcessingConfig / EmbeddingConfig / RerankConfig / EntityTypeConfig)
- 持久写入/删除 → ``aimlab.sag.operations`` (OperationContext / ProcessSourceRequest / OperationResult)
- 稳定分页/读取 → ``aimlab.sag.queries`` / ``aimlab.sag.records``
- 维护与状态   → ``aimlab.sag.maintenance`` / ``aimlab.sag.status``
- 启动模型探测 → ``aimlab.sag.preflight`` (verify_model_access)
- 显式流水线合同 → ``aimlab.sag.pipeline`` (SearchRequest / ChunkSetRef / EventSetRef 等)
- 异常层级   → ``aimlab.sag.exceptions`` (均继承自 :class:`SagError`)
"""

from aimlab.sag.__about__ import __version__
from aimlab.sag._document_identity import document_configuration_digest
from aimlab.sag._shared_runtime import EngineRuntime
from aimlab.sag.config import EngineConfig
from aimlab.sag.engine import DataEngine
from aimlab.sag.exceptions import SagError
from aimlab.sag.maintenance import MaintenancePolicy, MaintenanceResult
from aimlab.sag.observability import (
    EngineEvent,
    EngineObserver,
    OperationEvent,
    OperationEventKind,
    SearchEvent,
    SearchOutcome,
    SearchStrategyMetric,
)
from aimlab.sag.status import EngineCapabilities, EngineHealth, SchemaStatus
from aimlab.sag.strategies import available_strategies

__all__ = [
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
]
