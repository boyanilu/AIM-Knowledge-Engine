"""后端适配器层。

定义 LLM/Embedding/Rerank/VectorStore/RelationalStore 的适配器接口 + 能力模型 +
按 provider 名的工厂/注册表(对齐 cognee)。默认实现包装现有客户端,行为不变。

用法::

    from aimlab.sag.core.adapters import registry
    emb = registry.create_embedding()            # 默认 openai
    vec = registry.create_vector_store("es")      # 显式选 provider
    caps = registry.capabilities("vector", "es")  # 查询能力
"""

from aimlab.sag.core.adapters.capabilities import (
    Capability,
    MissingCapabilityError,
    has_capability,
    require_capability,
)
from aimlab.sag.core.adapters.dimensions import inspect_vector_dimensions
from aimlab.sag.core.adapters.inference import (
    build_response_format,
    embedding_formatter_version,
    probe_jev,
    truncate_for_embedding,
)
from aimlab.sag.core.adapters.interfaces import (
    EmbeddingAdapter,
    LLMAdapter,
    RelationalStore,
    RerankAdapter,
    VectorStore,
)
from aimlab.sag.core.adapters.models import (
    BulkResult,
    FailedItem,
    Filter,
    VectorDeleteCallback,
    VectorHit,
    VectorQuery,
    VectorRecord,
    VectorTableResult,
)
from aimlab.sag.core.adapters.registry import AdapterRegistry

__all__ = [
    "AdapterRegistry",
    "Capability",
    "BulkResult",
    "FailedItem",
    "Filter",
    "MissingCapabilityError",
    "build_response_format",
    "embedding_formatter_version",
    "has_capability",
    "inspect_vector_dimensions",
    "probe_jev",
    "require_capability",
    "truncate_for_embedding",
    "LLMAdapter",
    "EmbeddingAdapter",
    "RerankAdapter",
    "VectorStore",
    "VectorDeleteCallback",
    "VectorTableResult",
    "VectorHit",
    "VectorQuery",
    "VectorRecord",
    "RelationalStore",
]
