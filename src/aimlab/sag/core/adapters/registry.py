"""适配器工厂 + provider 注册表(对齐 cognee 的 create_*_engine)。

按 `provider` 名选择实现并实例化;支持运行时 `register` 注入自定义/测试适配器。
默认 provider 为零基础设施本地栈(llm/embedding/rerank=openai、vector=lancedb、
relational=sqlite),不显式配置即可本地零服务运行。
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from aimlab.sag.core.adapters import defaults
from aimlab.sag.core.adapters.capabilities import Capability
from aimlab.sag.exceptions import ConfigError


def _remote_store(provider: str, **kwargs: Any) -> Any:
    # Keep optional remote clients off the default SQLite + LanceDB import path.
    from aimlab.sag.core.adapters.remote_adapter import (
        InfinityVectorStoreAdapter,
        MilvusVectorStoreAdapter,
        QdrantVectorStoreAdapter,
    )

    adapter = {
        "milvus": MilvusVectorStoreAdapter,
        "qdrant": QdrantVectorStoreAdapter,
        "infinity": InfinityVectorStoreAdapter,
    }[provider]
    return adapter(**kwargs)


# kind -> {provider -> factory(**kwargs) -> adapter}
_BUILTINS: dict[str, dict[str, Callable[..., Any]]] = {
    "llm": {"openai": defaults.OpenAILLMAdapter},
    "vlm": {"openai": defaults.OpenAIVLMAdapter},
    "embedding": {"openai": defaults.OpenAIEmbeddingAdapter},
    "rerank": {"openai": defaults.HTTPRerankAdapter},
    "vector": {
        "es": defaults.ESVectorStore,
        "lancedb": defaults.LanceDBVectorStore,
        "pgvector": defaults.PgVectorStoreAdapter,
        "paradedb": defaults.ParadeDBVectorStoreAdapter,
        "oceanbase": defaults.OceanBaseVectorStoreAdapter,
        "milvus": partial(_remote_store, "milvus"),
        "qdrant": partial(_remote_store, "qdrant"),
        "infinity": partial(_remote_store, "infinity"),
    },
    "relational": {
        "dm": lambda **kw: defaults.SqlAlchemyRelationalStore(provider="dm", **kw),
        "opengauss": lambda **kw: defaults.SqlAlchemyRelationalStore(provider="opengauss", **kw),
        "mysql": lambda **kw: defaults.SqlAlchemyRelationalStore(provider="mysql", **kw),
        "postgres": lambda **kw: defaults.SqlAlchemyRelationalStore(provider="postgres", **kw),
        "sqlite": lambda **kw: defaults.SqlAlchemyRelationalStore(provider="sqlite", **kw),
        "oceanbase": lambda **kw: defaults.SqlAlchemyRelationalStore(provider="oceanbase", **kw),
    },
}

# 不显式配置时的默认 provider(= 零基础设施本地栈)
_DEFAULTS: dict[str, str] = {
    "llm": "openai",
    "vlm": "openai",
    "embedding": "openai",
    "rerank": "openai",
    "vector": "lancedb",
    "relational": "sqlite",
}


class AdapterRegistry:
    """A private set of adapter factories. New registries start with built-in providers."""

    def __init__(self) -> None:
        self._providers = {kind: factories.copy() for kind, factories in _BUILTINS.items()}

    def copy(self) -> AdapterRegistry:
        clone = AdapterRegistry()
        clone._providers = {kind: factories.copy() for kind, factories in self._providers.items()}
        return clone

    def register(self, kind: str, provider: str, factory: Callable[..., Any]) -> None:
        """注册(或覆盖)一个 provider 实现;用于扩展后端或测试注入。"""
        if kind not in self._providers:
            raise ConfigError(f"未知适配器类别 '{kind}';可选:{', '.join(self._providers)}")
        self._providers[kind][provider] = factory

    def create(self, kind: str, provider: str | None = None, **kwargs: Any) -> Any:
        """按类别 + provider 创建适配器实例。provider 为空则用默认。"""
        if kind not in self._providers:
            raise ConfigError(f"未知适配器类别 '{kind}';可选:{', '.join(self._providers)}")
        name = provider or _DEFAULTS[kind]
        impls = self._providers[kind]
        if name not in impls:
            raise ConfigError(f"适配器 '{kind}' 无 provider '{name}';已注册:{', '.join(impls)}")
        return impls[name](**kwargs)

    def create_llm(self, provider: str | None = None, **kwargs: Any) -> Any:
        return self.create("llm", provider, **kwargs)

    def create_vlm(self, provider: str | None = None, **kwargs: Any) -> Any:
        return self.create("vlm", provider, **kwargs)

    def create_embedding(self, provider: str | None = None, **kwargs: Any) -> Any:
        # Hosts may replace the default adapter to apply per-request settings.
        # Never bypass an explicit provider or a registered host factory.
        config = kwargs.get("config")
        default_factory = self._providers["embedding"].get(_DEFAULTS["embedding"])
        if (
            provider is None
            and config is not None
            and default_factory is defaults.OpenAIEmbeddingAdapter
        ):
            from aimlab.sag.multimodal.embedding import (
                DashScopeEmbeddingAdapter,
                is_qwen_vl_embedding,
            )

            if is_qwen_vl_embedding(getattr(config, "model", "") or ""):
                return DashScopeEmbeddingAdapter(config)
        return self.create("embedding", provider, **kwargs)

    def create_rerank(self, provider: str | None = None, **kwargs: Any) -> Any:
        return self.create("rerank", provider, **kwargs)

    def create_vector_store(self, provider: str | None = None, **kwargs: Any) -> Any:
        return self.create("vector", provider, **kwargs)

    def create_relational_store(self, provider: str | None = None, **kwargs: Any) -> Any:
        return self.create("relational", provider, **kwargs)

    def capabilities(
        self, kind: str, provider: str | None = None, **kwargs: Any
    ) -> frozenset[Capability]:
        """查询某后端声明的能力集合(存储类适配器)。"""
        inst = self.create(kind, provider, **kwargs)
        return getattr(inst, "capabilities", frozenset())

    def available_providers(self, kind: str) -> list[str]:
        """列出某类别已注册的 provider 名。"""
        if kind not in self._providers:
            raise ConfigError(f"未知适配器类别 '{kind}';可选:{', '.join(self._providers)}")
        return sorted(self._providers[kind])


# Standalone DataEngine callers retain the existing process-level extension API.
_default = AdapterRegistry()
_PROVIDERS = _default._providers
register = _default.register
create = _default.create
create_llm = _default.create_llm
create_vlm = _default.create_vlm
create_embedding = _default.create_embedding
create_rerank = _default.create_rerank
create_vector_store = _default.create_vector_store
create_relational_store = _default.create_relational_store
capabilities = _default.capabilities
available_providers = _default.available_providers
