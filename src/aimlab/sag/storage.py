"""公开存储组合入口。

宿主应用可在自己的 API/Worker 组合根中构建一次 ``StorageResources``，并明确
管理关系库与向量库的生命周期。相同连接参数只代表物理单库，两侧 runtime/连接池
仍始终独立。
"""

from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine

from aimlab.sag._partition import (
    delete_unpublished_partition_rows,
    partition_exists,
    pending_partition_delete,
)
from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    InfinityVectorConfig,
    LanceDBVectorConfig,
    MilvusVectorConfig,
    OceanBaseConnectionConfig,
    OceanBaseVectorConfig,
    ParadeDBVectorConfig,
    PgVectorConfig,
    PostgresConnectionConfig,
    PostgresTLSConfig,
    QdrantVectorConfig,
    RelationalConfig,
    RemoteVectorConfig,
    SQLTLSConfig,
    VectorConfig,
)
from aimlab.sag.core.adapters import (
    AdapterRegistry,
    BulkResult,
    FailedItem,
    Filter,
    VectorDeleteCallback,
    VectorHit,
    VectorQuery,
    VectorRecord,
    VectorTableResult,
    inspect_vector_dimensions,
)
from aimlab.sag.core.adapters.dimensions import (
    LanceDBInspection,
    inspect_lancedb_indexes,
    sqlite_has_content,
)
from aimlab.sag.core.resources import StorageResources
from aimlab.sag.core.resources import build_storage as _build_storage
from aimlab.sag.core.storage.generations import (
    discard_vector_generation,
    prepare_vector_generation,
    vector_generation_name,
)
from aimlab.sag.core.storage.index_schemas import valid_cosine_vector
from aimlab.sag.core.storage.oceanbase_batch import batch_oceanbase_entity_queries
from aimlab.sag.core.storage.runtime import SqlRuntime
from aimlab.sag.db.schema import SchemaValidationResult, inspect_existing_relations
from aimlab.sag.exceptions import SagError


def create_relational_engine(config: RelationalConfig) -> AsyncEngine:
    """Create a separate host-owned connection pool using the same SQL dialects.

    The caller owns disposal and DDL. This does not initialize an engine schema.
    """
    return SqlRuntime(config).engine()


def build_storage(
    config: Any = None, *, adapters: AdapterRegistry | None = None
) -> StorageResources:
    """Build public storage resources without leaking provider exceptions."""
    try:
        return _build_storage(config, adapters=adapters)
    except SagError:
        raise
    except Exception as exc:
        raise SagError.wrap(exc, operation="build_storage") from exc


__all__ = [
    "ElasticsearchVectorConfig",
    "BulkResult",
    "FailedItem",
    "Filter",
    "InfinityVectorConfig",
    "LanceDBInspection",
    "LanceDBVectorConfig",
    "MilvusVectorConfig",
    "OceanBaseConnectionConfig",
    "OceanBaseVectorConfig",
    "ParadeDBVectorConfig",
    "PgVectorConfig",
    "PostgresConnectionConfig",
    "PostgresTLSConfig",
    "QdrantVectorConfig",
    "RelationalConfig",
    "RemoteVectorConfig",
    "SQLTLSConfig",
    "SchemaValidationResult",
    "StorageResources",
    "VectorConfig",
    "VectorDeleteCallback",
    "VectorHit",
    "VectorQuery",
    "VectorRecord",
    "VectorTableResult",
    "batch_oceanbase_entity_queries",
    "build_storage",
    "create_relational_engine",
    "delete_unpublished_partition_rows",
    "discard_vector_generation",
    "inspect_existing_relations",
    "inspect_lancedb_indexes",
    "inspect_vector_dimensions",
    "partition_exists",
    "pending_partition_delete",
    "prepare_vector_generation",
    "sqlite_has_content",
    "valid_cosine_vector",
    "vector_generation_name",
]
